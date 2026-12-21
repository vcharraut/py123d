import gzip
import io
from pathlib import Path

import numpy as np
import pytest
import shapely
from py123d.datatypes import GenericDrivable, StopZone, StopZoneType
from py123d.parser.opendrive import opendrive_map_parser
from py123d.parser.opendrive.opendrive_map_parser import iter_xodr_map_objects
from py123d.parser.opendrive.utils.collection import collect_lanes, collect_topology
from py123d.parser.opendrive.utils.id_system import lane_key
from py123d.parser.opendrive.utils.speed_sign_helper import load_speed_signs, split_sections_at_speed_signs
from py123d.parser.opendrive.utils.stop_zone_helper import (
    _REACH_MARGIN,
    _STOP_LINE_DEPTH,
    _VEHICLE_HALF_LENGTH,
    load_stop_signs,
    load_traffic_lights,
)
from py123d.parser.opendrive.xodr_parser.lane import eval_borders, section_at
from py123d.parser.opendrive.xodr_parser.opendrive import load_xodr

CARLA_MAPS = Path(opendrive_map_parser.__file__).parent / "carla_maps"


@pytest.fixture(scope="module")
def town07():
    return list(iter_xodr_map_objects(CARLA_MAPS / "Town07.xodr.gz"))


class TestTown07:
    def test_every_stop_sign_has_a_stop_zone(self, town07):
        """CARLA 1.0's stop test reaches all 19 stop signs (0.9.16 reached 9)."""
        stop_zones = [o for o in town07 if isinstance(o, StopZone) and o.stop_zone_type == StopZoneType.STOP_SIGN]
        assert len(stop_zones) == 19
        assert sum(str(zone.object_id).startswith("carla_") for zone in stop_zones) == 19

    def test_junction_road_is_as_wide_as_carla_paves_it(self, town07):
        """Junction 543 has no shoulder lane in the OpenDRIVE file, CARLA paves it as wide as the roads entering it."""
        beyond_the_turning_lane = shapely.Point(-104.0, -112.0)
        drivables = [shapely.Polygon(o.outline.array[:, :2]) for o in town07 if isinstance(o, GenericDrivable)]
        assert any(drivable.contains(beyond_the_turning_lane) for drivable in drivables)


def test_lights_on_the_lanes_of_a_carla_stop_sign_share_its_line():
    """Town03 stop signs 37 and 38 act on lanes with a light: CARLA scores the stop whatever the light shows, and a
    vehicle stopped there must also hold for the red light, so both have one line."""
    zones = [o for o in iter_xodr_map_objects(CARLA_MAPS / "Town03.xodr.gz") if isinstance(o, StopZone)]
    signs = [z for z in zones if z.stop_zone_type == StopZoneType.STOP_SIGN]
    lights = [z for z in zones if z.stop_zone_type == StopZoneType.TRAFFIC_LIGHT]
    shared = [(light, sign) for light in lights for sign in signs if set(light.lane_ids) & set(sign.lane_ids)]
    assert len(shared) == 2
    assert all(light.shapely_polygon.equals(sign.shapely_polygon) for light, sign in shared)


def test_light_lines_inside_a_long_junction_lie_on_carlas_line():
    """Two Town06 junctions start 6 and 13 m before the place where CARLA scores their lights, on a road that turns."""
    zones = [o for o in iter_xodr_map_objects(CARLA_MAPS / "Town06.xodr.gz") if isinstance(o, StopZone)]
    lights = [z.shapely_polygon for z in zones if z.stop_zone_type == StopZoneType.TRAFFIC_LIGHT]
    roads, *_ = load_xodr(CARLA_MAPS / "Town06.xodr.gz")
    for road_id, lane_id, s in (end for ends in load_traffic_lights("Town06").values() for end in ends):
        borders = eval_borders(roads[road_id], section_at(roads[road_id], s), np.array([s]))
        point = shapely.Point(0.5 * (borders[lane_id] + borders[lane_id - np.sign(lane_id)])[0, :2])
        assert min(light.distance(point) for light in lights) < 0.6


@pytest.mark.parametrize("town", ["Town03", "Town04", "Town05", "Town06", "Town07", "Town10HD"])
def test_carla_stop_sign_lines_keep_upstream_stopping_window(town):
    """CARLA stop-sign lines sit near the downstream end of CARLA's affected stretch so stopping up to 5 m upstream of
    the line keeps the ego centre inside [last, first], without collapsing on short end_key lanes or pushing a shared
    red-light line past CARLA's RunningRedLightTest tail bound."""
    xodr_path = CARLA_MAPS / f"{town}.xodr.gz"
    zones = [o for o in iter_xodr_map_objects(xodr_path) if isinstance(o, StopZone)]
    stop_zones = [z for z in zones if z.stop_zone_type == StopZoneType.STOP_SIGN]
    light_lanes = {lid for z in zones if z.stop_zone_type == StopZoneType.TRAFFIC_LIGHT for lid in z.lane_ids}

    roads, junctions, _ = load_xodr(xodr_path)
    split_sections_at_speed_signs(roads, load_speed_signs(town))
    lanes, *_ = collect_lanes(roads)
    all_successors, all_predecessors, is_lane, *_ = collect_topology(roads, junctions, lanes)
    carla_lights = load_traffic_lights(town)

    by_sign = {}
    for zone in stop_zones:
        assert zone.shapely_polygon.area > 0.1
        oid = str(zone.object_id)
        if oid.startswith("carla_stop_sign_"):
            by_sign.setdefault(int(oid.split("_")[3]), []).append(zone)

    def centre_at(lane, s_val):
        borders = eval_borders(roads[lane["road"]], lane["section"], np.array([s_val]))
        return shapely.Point(0.5 * (borders[lane["id"]] + borders[lane["id"] - np.sign(lane["id"])])[0, :2])

    for n, (kind, _, _, _, approaches) in enumerate(load_stop_signs(town) or []):
        if kind != "stop":
            continue
        for road_id, lane_id, s, first, last, end_road, end_lane, end_s in approaches:
            key = lane_key(road_id, section_at(roads[road_id], s), lane_id)
            if key not in is_lane:
                continue
            end_key = lane_key(end_road, section_at(roads[end_road], end_s), end_lane)
            ctrl = [sk for sk in all_successors[key] if sk in is_lane] or [key]
            zone = next(z for z in by_sign[n] if set(ctrl) & set(z.lane_ids))
            zpt = zone.shapely_polygon.centroid
            best_ck = min(
                ctrl,
                key=lambda ck: shapely.LineString(0.5 * (lanes[ck]["inner"] + lanes[ck]["outer"])[:, :2]).distance(zpt),
            )
            chain = ([all_predecessors[key][0]] if all_predecessors.get(key) else []) + [key, best_ck]
            path = shapely.LineString(np.vstack([0.5 * (lanes[k]["inner"] + lanes[k]["outer"])[:, :2] for k in chain]))
            downstream_from_last = path.project(zpt) - path.project(centre_at(lanes[end_key], end_s))
            to_last = _VEHICLE_HALF_LENGTH - downstream_from_last
            window = (first - last) - to_last
            if set(ctrl) & light_lanes:
                # Shared with a traffic light (Town03): stays inside [last, first] and keeps ego tail before CARLA's
                # red-light line.
                assert to_last >= 0.4
                assert window >= 1.0
                for pts in carla_lights.values():
                    for lr, ll, ls in pts:
                        lkey = lane_key(lr, section_at(roads[lr], ls), ll)
                        if lkey == best_ck:
                            tail_s = path.project(zpt) - 1.8 * _VEHICLE_HALF_LENGTH
                            light_s = path.project(centre_at(lanes[lkey], ls))
                            assert light_s - tail_s >= 0.4
            elif (town, n) in (("Town03", 5), ("Town03", 6)):
                # Painted 11 m into the junction, just before a merging lane: these lines stay on their paint.
                assert to_last >= -0.1
                assert window >= 3.0
            else:
                assert to_last >= -0.1
                assert window >= min(5.0, (first - last) - _REACH_MARGIN - _STOP_LINE_DEPTH - 0.05)


@pytest.fixture(scope="module")
def town04():
    return list(iter_xodr_map_objects(CARLA_MAPS / "Town04.xodr.gz"))


class TestTown04:
    def test_light_lines_behind_a_junction_just_before_lie_on_carlas_line(self, town04):
        """Lights 143 and 144 face approaches that cross a junction just before theirs: their lines lie where CARLA
        scores a red light (its last waypoint before the first junction), not 7.5 m on at the second junction."""
        lights = [
            o.shapely_polygon
            for o in town04
            if isinstance(o, StopZone) and o.stop_zone_type == StopZoneType.TRAFFIC_LIGHT
        ]
        for carla_line in (shapely.Point(329.4, 172.3), shapely.Point(311.2, 187.9)):
            assert min(light.distance(carla_line) for light in lights) < 0.6


@pytest.fixture(scope="module")
def town15():
    return list(iter_xodr_map_objects(CARLA_MAPS / "Town15.xodr.gz"))


class TestTown15:
    def test_stop_and_yield_zones_come_from_the_carla_signs(self, town15):
        """Every one of CARLA's 62 signs has a zone; the painted stop lines duplicate traffic-light and yield lines."""
        zones = [o for o in town15 if isinstance(o, StopZone) and o.stop_zone_type != StopZoneType.TRAFFIC_LIGHT]
        assert {str(zone.object_id).split("_")[3] for zone in zones} == {str(n) for n in range(62)}


def test_the_nurec_xodr_options_leave_the_map_unchanged():
    """NuRec passes the previous parser's options with an opened file; the parser accepts and ignores them."""
    xodr = gzip.decompress((CARLA_MAPS / "Town01.xodr.gz").read_bytes())
    plain = [o.object_id for o in iter_xodr_map_objects(io.BytesIO(xodr))]
    nurec = iter_xodr_map_objects(
        xodr_file=io.BytesIO(xodr),
        interpolation_step_size=1.0,
        connection_distance_threshold=0.1,
        internal_only=True,
    )
    assert [o.object_id for o in nurec] == plain
