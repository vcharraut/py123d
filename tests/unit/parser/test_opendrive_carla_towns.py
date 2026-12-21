import gzip
import io
from pathlib import Path

import pytest
import shapely

from py123d.datatypes import GenericDrivable, StopZone, StopZoneType
from py123d.parser.opendrive import opendrive_map_parser
from py123d.parser.opendrive.opendrive_map_parser import iter_xodr_map_objects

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
