import json
from pathlib import Path
from typing import Any, Dict, Final, Generator, List, Optional, Tuple

import numpy as np
import numpy.typing as npt
import shapely

from py123d.datatypes import BaseMapObject, StopZone, StopZoneType
from py123d.geometry.polyline import Polyline3D
from py123d.parser.opendrive.utils.id_system import lane_key
from py123d.parser.opendrive.xodr_parser.lane import eval_borders, section_at

_STOP_LINE_DEPTH: Final[float] = 0.5  # [m]
_STOP_LINE_SEARCH: Final[float] = 15.0  # [m], upstream distance searched for painted stop lines / crosswalks
_STOP_LINE_JUNCTION_SEARCH: Final[float] = 20.0  # [m], painted stop lines inside junctions lie close to the entry
_STOP_LINE_MAX_TURN: Final[float] = 30.0  # [deg], ... before the junction lane turns
_STOP_LINE_MIN_ANGLE: Final[float] = 60.0  # [deg], painted stop lines must cross the lane at least this steeply
_STOP_LINE_MERGE: Final[float] = 0.2  # [m], stop lines of one signal group or sign closer than this are one line
# NOTE: CARLA counts a stop at a stop sign only while the vehicle's centre is in the sign's affected stretch; a vehicle
# stopping at the line has its centre this far behind it (CARLA leaderboard hero vehicle, Lincoln MKZ 2020).
_VEHICLE_HALF_LENGTH: Final[float] = 2.45  # [m]
_REACH_MARGIN: Final[float] = 0.5  # [m], kept inside the affected stretch
# NOTE: A vehicle clearing a stop sign up to this far upstream of the stop line must still have its centre inside
# CARLA's affected stretch, so CARLA stop-sign lines sit near the downstream end of the stretch.
_STOP_TRIGGER_DEPTH: Final[float] = 5.0  # [m]
# NOTE: CARLA's red-light test fires when the vehicle's tail (from 0.8 half lengths behind its centre) crosses the line
# at the junction entry: a painted line further past the entry than this is no traffic-light stop line.
_RED_LIGHT_PAST: Final[float] = 1.8 * _VEHICLE_HALF_LENGTH - _REACH_MARGIN  # [m]
_YIELD_BACK: Final[float] = 1.0  # [m], yield lines lie this far before the first lane of another road they meet ...
_YIELD_MERGE: Final[float] = 10.0  # [m], ... where it is at least this far into the junction (merge ramps)
# NOTE: Exported from CARLA 0.9.16 (scripts/opendrive_parity/export_stop_signs.py), in the OpenDRIVE frame: ("stop" |
# "yield", x, y, z, [(road id, lane id, s, first, last, road id, lane id, s)]) of every traffic.stop / traffic.yield
# actor: its trigger volume centre and, per approach lane, the lane's last position before the junction, the distances
# before it of the first and last lane centre positions where scenario_runner's RunningStopTest counts a vehicle as
# affected (negative: inside the junction), and the last of these positions.
_CARLA_SIGNS_FILE: Final[Path] = Path(__file__).parents[1] / "carla_maps" / "stop_signs.json"
# NOTE: Exported from CARLA 1.0 (scripts/opendrive_parity/export_traffic_lights.py): [signal id, [(road id, lane id, s)]]
# of every traffic light, the lane positions where the leaderboard's RunningRedLightTest scores it (its tail crossing).
_CARLA_LIGHTS_FILE: Final[Path] = Path(__file__).parents[1] / "carla_maps" / "traffic_lights.json"
_LIGHT_LINE_PAST: Final[float] = 1.0  # [m], a light's stop line at the entry further past CARLA's line moves onto it
_LIGHT_LINE_SEARCH: Final[float] = 15.0  # [m], downstream distance searched from CARLA's line for the stop line
_CARLA_SIGN_TYPES: Final[Dict[str, StopZoneType]] = {"stop": StopZoneType.STOP_SIGN, "yield": StopZoneType.YIELD_SIGN}
_SIGN_MATCH: Final[float] = 8.0  # [m], an OpenDRIVE stop line ending this close to a CARLA sign belongs to it


def iter_stop_zones(
    roads: Dict[int, Dict[str, Any]],
    lanes: Dict[str, Dict[str, Any]],
    is_lane: Dict[str, None],
    all_successors: Dict[str, List[str]],
    stop_lines: Dict[Tuple[str, bool], Tuple[StopZoneType, Optional[str], Optional[int], List[str]]],
    crosswalk_tree: shapely.STRtree,
    painted_tree: shapely.STRtree,
    painted_directions: npt.NDArray[np.float64],
    carla_signs: List[List[Any]],
    carla_lights: Dict[str, List[List[Any]]],
) -> Generator[BaseMapObject, None, Dict[str, List[StopZone]]]:
    """Yields stop zones of signal stop lines and CARLA stop / yield signs. Painted stop lines without a signal make
    no stop zone: on the CARLA towns they duplicate a signal's stop line or have no sign at all.

    The stop lines of one traffic-light signal group or one CARLA sign that lie side by side are merged into one stop
    zone.

    :param roads: Parsed roads, keyed by id.
    :param lanes: Lanes, keyed by lane id (see collect_lanes).
    :param is_lane: Ordered ids of py123d lanes.
    :param all_successors: Successors over all lanes.
    :param stop_lines: Stop zone type, signal group id, signal sequence and signal ids per (lane id, stop line at the
        lane start) (see collect_stop_lines).
    :param crosswalk_tree: Tree of the crosswalk polygons.
    :param painted_tree: Tree of the painted stop line areas.
    :param painted_directions: (n, 2) unit directions of the painted stop lines.
    :param carla_signs: CARLA stop and yield signs (see load_stop_signs), replacing the OpenDRIVE ones.
    :param carla_lights: Lane positions where CARLA scores each traffic-light signal (see load_traffic_lights).
    :return: Stop zones of each traffic-light signal, keyed by signal id, returned once all stop zones are yielded.
    """

    def section_range(lane: Dict[str, Any]) -> Tuple[float, float]:
        sections, road = roads[lane["road"]]["sections"], roads[lane["road"]]
        s_end = sections[lane["section"] + 1]["s"] if lane["section"] + 1 < len(sections) else road["length"]
        return sections[lane["section"]]["s"], s_end

    sense = lambda k: 1.0 if lanes[k]["id"] <= 0 else -1.0
    lane_end = lambda k: section_range(lanes[k])[1 if lanes[k]["id"] <= 0 else 0]
    lane_start = lambda k: section_range(lanes[k])[0 if lanes[k]["id"] <= 0 else 1]

    def ahead_of(key: str, s: float, target: str, s_target: float) -> Optional[float]:
        # Distance in driving direction from s on lane key to s_target on lane target, along successors, if the target
        # lies ahead within _LIGHT_LINE_SEARCH.
        todo = [(key, (lane_start(key) - s) * sense(key))]
        while todo:
            k, offset = todo.pop()
            if k == target and (d := offset + (s_target - lane_start(k)) * sense(k)) >= 0.0:
                return d
            offset += abs(lane_end(k) - lane_start(k))
            if offset < _LIGHT_LINE_SEARCH:
                todo += [(n, offset) for n in all_successors.get(k, [])]
        return None

    def lane_hits(
        key: str,
        from_end: bool,
        tree: shapely.STRtree,
        length: float = _STOP_LINE_SEARCH,
        directions: Optional[npt.NDArray[np.float64]] = None,
    ) -> npt.NDArray[np.float64]:
        # s positions (0.1 m apart, walking away from the lane end or start) whose lane centre lies in a tree geometry.
        # With line directions, only lines crossing the lane at more than _STOP_LINE_MIN_ANGLE count.
        lane, (s0, s1) = lanes[key], section_range(lanes[key])
        forward = lane["id"] <= 0
        s_from = (s1 if forward else s0) if from_end else (s0 if forward else s1)
        s_near = np.linspace(s_from, s_from + (-1 if forward == from_end else 1) * length, int(length / 0.1) + 1)
        s_near = s_near[(s_near >= s0) & (s_near <= s1)]
        borders = eval_borders(roads[lane["road"]], lane["section"], s_near)
        if len(s_near) < 2:
            return np.zeros(0)
        centres = 0.5 * (borders[lane["id"]] + borders[lane["id"] - np.sign(lane["id"])])[:, :2]
        points, geometries = tree.query(shapely.points(centres), predicate="intersects")
        if directions is not None:
            tangents = np.gradient(centres, axis=0)
            tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
            alignment = np.abs(np.sum(tangents[points] * directions[geometries], axis=1))
            crossing = alignment < np.cos(np.radians(_STOP_LINE_MIN_ANGLE))
            # NOTE: The lane must not have turned yet (painted lines of other approaches cross turning lanes).
            straight = np.sum(tangents[points] * tangents[0], axis=1) > np.cos(np.radians(_STOP_LINE_MAX_TURN))
            points = points[crossing & straight]
        return s_near[np.unique(points)]

    def stop_zone(
        object_id: str,
        zone_type: StopZoneType,
        key: str,
        s_stop: float,
        controlled: List[str],
        painted: bool = False,
        phase_idx: Optional[int] = None,
        approach: Optional[str] = None,
        move: Optional[Tuple[npt.NDArray[np.float64], ...]] = None,
    ) -> StopZone:
        # NOTE: The 0.5 m strip lies upstream of the stop position, across the full lane width (oriented along the
        # painted line if there is one, else square to the end of the approach lane if given), then moved if
        # given (from a point, by a rotation, to a point). The controlled lanes start at the stop line (junction lanes),
        # like traffic-light lane connectors.
        lane, (s0, s1) = lanes[key], section_range(lanes[key])
        upstream = -np.sign(0.5 - lane["id"]) * _STOP_LINE_DEPTH
        s_pair = np.clip(np.array([s_stop + upstream, s_stop]), s0, s1)
        # NOTE: A stop position at the lane start has no lane upstream: the strip lies just downstream instead.
        s_pair = s_pair if s_pair[0] != s_pair[1] else np.clip(np.array([s_stop - upstream, s_stop]), s0, s1)
        borders = eval_borders(roads[lane["road"]], lane["section"], s_pair)
        inner, outer = borders[lane["id"] - np.sign(lane["id"])], borders[lane["id"]]
        if painted or approach is not None:
            behind, centre = 0.5 * (inner + outer)
            depth = _STOP_LINE_DEPTH
            if painted:
                across = painted_directions[painted_tree.nearest(shapely.Point(centre[:2]))]
            else:
                # NOTE: In a curve, the strip is longer on the lane than along the road's reference line.
                depth = np.linalg.norm(centre[:2] - behind[:2])
                across = (lanes[approach]["outer"][-1] - lanes[approach]["inner"][-1])[:2]
                across = across / np.linalg.norm(across)
            across = across * np.sign(np.dot(across, outer[1, :2] - inner[1, :2]))
            back = np.array([-across[1], across[0]])
            back = back * (1.0 if np.dot(back, inner[0, :2] - inner[1, :2]) >= 0 else -1.0)
            half = 0.5 * np.linalg.norm(outer[1, :2] - inner[1, :2])
            ends = np.array([centre[:2] - half * across, centre[:2] + half * across])
            inner = np.column_stack([np.vstack([ends[0] + depth * back, ends[0]]), inner[:, 2]])
            outer = np.column_stack([np.vstack([ends[1] + depth * back, ends[1]]), outer[:, 2]])
        if move is not None:
            start, rotation, end = move
            inner[:, :2] = (inner[:, :2] - start) @ rotation.T + end
            outer[:, :2] = (outer[:, :2] - start) @ rotation.T + end
        return StopZone(
            object_id=object_id,
            stop_zone_type=zone_type,
            outline=Polyline3D.from_array(np.vstack([inner, outer[::-1], inner[:1]])),
            lane_ids=controlled,
            # NOTE: The controlled lanes are junction lanes, whose junction is the stop zone's intersection.
            intersection_id=lanes[controlled[0]]["junction"] if lanes[controlled[0]]["junction"] != -1 else None,
            phase_idx=phase_idx,
        )

    # NOTE: (lane id, stop line at the lane start, type, signal sequence, merge group, signal ids, CARLA reach: range of
    # distances of the line before the junction entry and the lane id and s of its last position, or None). CARLA signs
    # act on the approach lanes that reach them.
    traffic_light = StopZoneType.TRAFFIC_LIGHT
    entries = [
        (key, at_start, zone_type, sequence, ("signal", group) if zone_type == traffic_light else None, signals, None)
        for (key, at_start), (zone_type, group, sequence, signals) in stop_lines.items()
    ]
    # NOTE: A light on the lanes of a CARLA stop sign shares the sign's line (below). Keep that line upstream enough
    # that a vehicle stopped at it keeps its tail before CARLA's red-light line.
    light_before: Dict[str, float] = {}
    for (lkey, at_start), (zone_type, _, _, signals) in stop_lines.items():
        if zone_type != traffic_light:
            continue
        lctrl = [lkey] if at_start else [s for s in all_successors[lkey] if s in is_lane] or [lkey]
        s_ref = lane_start(lkey) if at_start else lane_end(lkey)
        befores = []
        for signal in dict.fromkeys(signals):
            for road_id, lane_id, s_carla in carla_lights.get(signal, []):
                ckey = lane_key(road_id, section_at(roads[road_id], s_carla), lane_id)
                if ckey not in lanes:
                    continue
                if (d := ahead_of(ckey, s_carla, lkey, s_ref)) is not None:
                    befores.append(d)
                elif (d := ahead_of(lkey, s_ref, ckey, s_carla)) is not None:
                    befores.append(-d)
        if befores:
            most_upstream = max(befores)
            for lane_id in lctrl:
                light_before[lane_id] = max(light_before.get(lane_id, -np.inf), most_upstream)

    for n, (kind, _, _, _, approaches) in enumerate(carla_signs):
        for road_id, lane_id, s, first, last, end_road, end_lane, end_s in approaches:
            key = lane_key(road_id, section_at(roads[road_id], s), lane_id)
            if key not in is_lane:
                continue
            end_key = lane_key(end_road, section_at(roads[end_road], end_s), end_lane)
            # NOTE: CARLA scores stop signs only: the vehicle's centre must stop in the affected stretch. Its front stops at
            # the middle of the stop zone's strip (the stop line drawn through it), half a strip before the stop position.
            # Shift the upper bound down by _STOP_TRIGGER_DEPTH so stopping up to that far upstream of the line still
            # lands inside the stretch, without pushing a line shared with a CARLA traffic light past its red-light bound.
            margin = min(_REACH_MARGIN, (first - last) / 2)
            back = _VEHICLE_HALF_LENGTH + _STOP_LINE_DEPTH / 2
            lo, hi_reach = last + margin - back, first - margin - back
            controlled = [s for s in all_successors[key] if s in is_lane] or [key]
            shared_lights = [light_before[c] for c in controlled if c in light_before]
            if shared_lights:
                lo = min(hi_reach, max(lo, max(shared_lights) - _RED_LIGHT_PAST - _STOP_LINE_DEPTH / 2))
            hi = max(lo, hi_reach - _STOP_TRIGGER_DEPTH)
            reach = (lo, hi, hi_reach, last, first, end_key, end_s) if kind == "stop" and end_key in lanes else None
            entries.append((key, False, _CARLA_SIGN_TYPES[kind], None, ("sign", n), [], reach))

    predecessors = {}
    for key, nexts in all_successors.items():
        for nxt in nexts:
            predecessors.setdefault(nxt, []).append(key)
    junction_polygons = {
        k: shapely.Polygon(np.vstack([lane["inner"], lane["outer"][::-1]])[:, :2]).buffer(0)
        for k, lane in lanes.items()
        if lane["junction"] != -1 and lane["type"] == "driving" and len(lane["inner"]) > 1
    }

    def conflict_point(approach: str, key: str) -> Optional[Tuple[float, str, float]]:
        # Where the path through the junction starting with a junction lane first overlaps a junction lane not reachable
        # from the approach: (distance along the path, lane id, s on it).
        junction = lanes[key]["junction"]
        own, todo = set(), [approach]
        while todo:
            for nxt in all_successors.get(todo.pop(), []):
                if nxt not in own and lanes[nxt]["junction"] == junction:
                    own.add(nxt)
                    todo.append(nxt)
        others = [p for k, p in junction_polygons.items() if lanes[k]["junction"] == junction and k not in own]
        path, walked = [key], 0.0
        while len(path) < 20 and all_successors.get(path[-1]):
            nxt = all_successors[path[-1]][0]
            if lanes[nxt]["junction"] != junction or nxt in path:
                break
            path.append(nxt)
        if not others:
            return None
        other_area = shapely.union_all(others)
        for k in path:
            lane = lanes[k]
            forward = lane["id"] <= 0
            s0, s1 = section_range(lane)
            # NOTE: Lane borders run in driving direction.
            centre = 0.5 * (lane["inner"] + lane["outer"])[:, :2]
            half = 0.5 * np.linalg.norm(lane["outer"][:, :2] - lane["inner"][:, :2], axis=1)
            steps = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(centre, axis=0), axis=1))])
            hit = shapely.distance(other_area, shapely.points(centre)) < half - 0.1
            if hit.any():
                i = int(np.argmax(hit))
                along = steps[i] / max(steps[-1], 1e-9) * (s1 - s0)
                return walked + steps[i], k, s0 + along if forward else s1 - along
            walked += steps[-1]
        return None

    def light_group(key: str, at_start: bool, merge_group: Any) -> Tuple[Any, int]:
        # The lanes of one approach to one light: its signal group and approach road.
        return merge_group, lanes[predecessors[key][0] if at_start and key in predecessors else key]["road"]

    def driving_direction(key: str, at_start: bool) -> npt.NDArray[np.float64]:
        # Unit direction of a lane at its start or end.
        centre = 0.5 * (lanes[key]["inner"] + lanes[key]["outer"])[:, :2]
        step = centre[1] - centre[0] if at_start else centre[-1] - centre[-2]
        return step / np.linalg.norm(step)

    # NOTE: Where CARLA's red-light line lies past the junction entry: (distance ahead, move of the line from the entry:
    # see stop_zone). Its positions on the lanes of one approach differ by up to a step: the nearest one moves the line
    # of all lanes, turned with the road.
    lights_past: Dict[Tuple[Any, int], Tuple[float, Tuple[npt.NDArray[np.float64], ...]]] = {}
    for key, at_start, _, _, merge_group, signal_ids, _ in entries:
        s_entry = lane_start(key) if at_start else lane_end(key)
        entry = 0.5 * (lanes[key]["inner"] + lanes[key]["outer"])[0 if at_start else -1, :2]
        for road_id, lane_id, s_carla in (end for signal in signal_ids for end in carla_lights.get(signal, [])):
            section = section_at(roads[road_id], s_carla)
            carla_key = lane_key(road_id, section, lane_id)
            if carla_key not in lanes or ahead_of(key, s_entry, carla_key, s_carla) is None:
                continue
            borders = eval_borders(roads[road_id], section, s_carla + np.array([-0.1, 0.0, 0.1]) * sense(carla_key))
            back, point, ahead = 0.5 * (borders[lane_id] + borders[lane_id - np.sign(lane_id)])[:, :2]
            (x0, y0), (x1, y1) = driving_direction(key, at_start), (ahead - back) / np.linalg.norm(ahead - back)
            cos, sin = x0 * x1 + y0 * y1, x0 * y1 - y0 * x1
            past = float(np.dot(point - entry, (x0, y0)))
            group = light_group(key, at_start, merge_group)
            if past > _LIGHT_LINE_PAST and (group not in lights_past or past < lights_past[group][0]):
                lights_past[group] = past, (entry, np.array([[cos, -sin], [sin, cos]]), point)

    merge_groups, signals_of = {}, {}
    for key, at_start, zone_type, signal_sequence, merge_group, signal_ids, reach in entries:
        controlled = [key] if at_start else [s for s in all_successors[key] if s in is_lane] or [key]
        # NOTE: The vehicle stops at the painted stop line (on the approach or the first junction lane), else at the
        # junction entry (CARLA BasicAgent stop waypoint, and CARLA's red-light line). Only OpenDRIVE stop and yield
        # signs fall back to a crosswalk on the approach. Painted lines past the entry do not count for a CARLA stop
        # sign that must be stopped at before it.
        painted_before = (
            lane_hits(key, True, painted_tree, directions=painted_directions) if not at_start else np.zeros(0)
        )
        past = _RED_LIGHT_PAST if zone_type == traffic_light else _STOP_LINE_JUNCTION_SEARCH
        painted_after = (
            lane_hits(controlled[0], False, painted_tree, past, painted_directions)
            if (controlled[0] != key or at_start) and (reach is None or reach[0] < 0)
            else np.zeros(0)
        )
        crossing = (
            lane_hits(key, True, crosswalk_tree)
            if not at_start and zone_type != traffic_light and merge_group is None
            else np.zeros(0)
        )
        painted = len(painted_before) + len(painted_after) > 0
        entry_key = controlled[0] if at_start else key
        s0, s1 = section_range(lanes[entry_key])
        forward = lanes[entry_key]["id"] <= 0
        s_entry = (s1 if forward else s0) if not at_start else (s0 if forward else s1)
        if len(painted_before):
            stop_key, s_stop = key, np.median(painted_before)
        elif len(painted_after):
            stop_key, s_stop = controlled[0], np.median(painted_after)
        elif len(crossing):
            stop_key = key
            s_stop = crossing.min() if lanes[key]["id"] <= 0 else crossing.max()
        else:
            stop_key, s_stop = entry_key, s_entry
        if zone_type == StopZoneType.YIELD_SIGN and not painted and not at_start:
            # NOTE: Without a painted line, a vehicle yields at the junction entry, or on merge ramps (whose junction
            # starts long before the merge) where its lane first meets a lane coming from another road.
            conflicts = [point for c in controlled if (point := conflict_point(key, c)) is not None]
            if conflicts and min(conflicts)[0] >= _YIELD_MERGE:
                _, stop_key, s_hit = min(conflicts)
                s_stop = s_hit - _YIELD_BACK * (1.0 if lanes[stop_key]["id"] <= 0 else -1.0)
        # NOTE: CARLA scores a red light where its tail crosses the light's line on the lane, at the last position before
        # the junction its trigger volume leads to (0.5 m steps), whatever the paint. On CARLA towns the light's line is
        # at the junction entry, or on CARLA's line where that lies further back (behind a junction just before) or
        # further on (lights_past: a trigger volume inside a junction that starts long before the crossing).
        carla_ends = [p for signal in signal_ids for p in carla_lights.get(signal, [])]
        if carla_ends:
            stop_key, s_stop, painted = entry_key, s_entry, False
        for road_id, lane_id, s_carla in carla_ends:
            carla_key = lane_key(road_id, section_at(roads[road_id], s_carla), lane_id)
            if carla_key in lanes and (ahead := ahead_of(carla_key, s_carla, stop_key, s_stop)) is not None:
                if ahead > _LIGHT_LINE_PAST:
                    stop_key, s_stop = carla_key, s_carla
                break
        if reach is not None:
            # NOTE: The line moves into CARLA's reach, given in distances before the junction entry (negative: past it,
            # on the first junction lane).
            lo, hi, hi_reach, last, first, end_key, end_s = reach
            if stop_key == key:
                before = (lane_end(key) - s_stop) * sense(key)
            else:
                before = (lane_start(stop_key) - s_stop) * sense(stop_key)
            # NOTE: A line painted this far into the junction guards a merge: past it, vehicles stop in the way.
            if len(painted_after) and before <= -_YIELD_MERGE:
                hi = max(hi, min(before, hi_reach))
            clamped = min(max(before, lo), hi)
            # NOTE: A line just past the entry would leave no room for the strip on the junction lane: it stays at the
            # entry if CARLA's stretch (without the margin) still holds the vehicle there.
            if -_STOP_LINE_DEPTH < clamped < 0 and last <= _VEHICLE_HALF_LENGTH <= first:
                clamped = 0.0
            if clamped != before:
                painted = False
                # NOTE: Past the entry, the line goes on the junction lane of the affected stretch, from its last
                # position.
                if clamped >= 0:
                    # NOTE: Short approach lanes hand the rest of the distance on to the lane before them.
                    stop_key, rest = key, clamped
                    while abs(lane_end(stop_key) - lane_start(stop_key)) < rest and predecessors.get(stop_key):
                        rest -= abs(lane_end(stop_key) - lane_start(stop_key))
                        stop_key = predecessors[stop_key][0]
                    s_stop = lane_end(stop_key) - rest * sense(stop_key)
                else:
                    # NOTE: When last lies near or before the lane end, shifting downstream can cross onto a successor
                    # lane; walk forward along successors just as clamped >= 0 walks backward along predecessors.
                    stop_key, rest = end_key, (end_s - lane_start(end_key)) * sense(end_key) + (last - clamped)
                    while abs(lane_end(stop_key) - lane_start(stop_key)) < rest and all_successors.get(stop_key):
                        rest -= abs(lane_end(stop_key) - lane_start(stop_key))
                        stop_key = all_successors[stop_key][0]
                    s_stop = lane_start(stop_key) + rest * sense(stop_key)
        sign = merge_group is not None and merge_group[0] == "sign"
        object_id = f"carla_{zone_type.name.lower()}_{merge_group[1]}_{key}" if sign else f"stop_{key}"
        zone = stop_zone(
            object_id + ("_start" if at_start else ""),
            zone_type,
            stop_key,
            s_stop,
            controlled,
            painted,
            signal_sequence,
            # NOTE: A junction lane may already turn at the line, which still faces the approach.
            key if reach is not None and clamped < 0 else None,
            lights_past.get(light_group(key, at_start, merge_group), (0.0, None))[1],
        )
        signals_of[zone.object_id] = signal_ids
        if merge_group is not None:
            merge_groups.setdefault(merge_group, []).append(zone)
            continue
        yield zone

    # NOTE: CARLA scores a stop sign whatever the light shows, and a vehicle stopped at it lies past a light line at the
    # junction entry (Town03). A light on the lanes of a CARLA stop sign shares the sign's line.
    sign_outlines = {
        lane_id: zone.outline
        for (kind, _), zones in merge_groups.items()
        if kind == "sign"
        for zone in zones
        if zone.stop_zone_type == StopZoneType.STOP_SIGN
        for lane_id in zone.lane_ids
    }
    for (kind, _), zones in merge_groups.items():
        for i, zone in enumerate(zones):
            shared = [sign_outlines[lane_id] for lane_id in zone.lane_ids if lane_id in sign_outlines]
            if kind == "signal" and shared:
                zones[i] = StopZone(
                    object_id=zone.object_id,
                    stop_zone_type=zone.stop_zone_type,
                    outline=shared[0],
                    lane_ids=zone.lane_ids,
                    intersection_id=zone.intersection_id,
                    phase_idx=zone.phase_idx,
                )

    # NOTE: The stop lines of one signal group or sign that lie side by side are one stop line across the road: one stop
    # zone controlling the lanes of all of them. Closing (buffer out, then in) bridges the gaps between their strips.
    close = lambda polygon: polygon.buffer(_STOP_LINE_MERGE, join_style="mitre").buffer(
        -_STOP_LINE_MERGE, join_style="mitre"
    )
    closed = {
        group: close(shapely.union_all([zone.shapely_polygon for zone in zones]))
        for group, zones in merge_groups.items()
    }
    merged_lines = [
        (group, merge_groups[group], line)
        for group, area in closed.items()
        for line in shapely.get_parts(area)
        if not line.is_empty
    ]
    grouped = []
    for group, zones, line in merged_lines:
        members = [zone for zone in zones if line.intersects(zone.shapely_polygon.representative_point())]
        if len(members) == 1:
            grouped.append((group, members[0], members))
            continue
        corners = np.vstack([zone.outline.array for zone in members])
        xy = np.array(line.simplify(0.01).exterior.coords)
        heights = corners[np.argmin(np.linalg.norm(xy[:, None] - corners[None, :, :2], axis=2), axis=1), 2]
        merged = StopZone(
            object_id=members[0].object_id,
            stop_zone_type=members[0].stop_zone_type,
            outline=Polyline3D.from_array(np.column_stack([xy, heights])),
            lane_ids=list(dict.fromkeys(lane_id for zone in members for lane_id in zone.lane_ids)),
            intersection_id=members[0].intersection_id,
            phase_idx=members[0].phase_idx,
        )
        grouped.append((group, merged, members))
    # NOTE: Zero-depth strips (stop position clipped at the lane end) vanish in the closing and stay as they are.
    grouped += [
        (group, zone, [zone])
        for group, zones in merge_groups.items()
        for zone in zones
        if not closed[group].intersects(zone.shapely_polygon.representative_point())
    ]
    yield from (zone for _, zone, _ in grouped)
    zones_of_signal = {}
    for (kind, _), zone, members in grouped:
        signal_ids = [s for member in members for s in signals_of[member.object_id]] if kind == "signal" else []
        for signal_id in dict.fromkeys(signal_ids):
            zones_of_signal.setdefault(signal_id, []).append(zone)

    return zones_of_signal


def unreached_sign_stop_lines(
    stop_lines: Dict[Tuple[str, bool], Tuple[StopZoneType, Optional[str], Optional[int], List[str]]],
    lanes: Dict[str, Dict[str, Any]],
    carla_signs: List[List[Any]],
) -> Dict[Tuple[str, bool], Tuple[StopZoneType, Optional[str], Optional[int], List[str]]]:
    """Keeps the stop lines CARLA's signs do not replace: those of traffic lights, and the OpenDRIVE stop lines of
    the signs CARLA's stop test reaches on no lane (the sign stands in the town all the same).

    :param stop_lines: Stop lines per (lane id, stop line at the lane start) (see collect_stop_lines).
    :param lanes: Lanes, keyed by lane id (see collect_lanes).
    :param carla_signs: CARLA stop and yield signs (see load_stop_signs).
    :return: The stop lines kept.
    """
    ends = {
        key: 0.5 * (lanes[key[0]]["inner"] + lanes[key[0]]["outer"])[0 if key[1] else -1, :2]
        for key, line in stop_lines.items()
        if line[0] != StopZoneType.TRAFFIC_LIGHT
    }
    kept = set()
    for kind, x, y, _, approaches in carla_signs:
        near = {
            key: float(np.linalg.norm(end - (x, y)))
            for key, end in ends.items()
            if stop_lines[key][0] == _CARLA_SIGN_TYPES[kind]
        }
        if approaches or not near or min(near.values()) >= _SIGN_MATCH:
            continue
        # NOTE: The signal of the nearest stop line may hold for several lanes.
        signals = set(stop_lines[min(near, key=near.get)][3])
        kept |= {key for key in ends if signals & set(stop_lines[key][3])}
    return {key: line for key, line in stop_lines.items() if line[0] == StopZoneType.TRAFFIC_LIGHT or key in kept}


def load_traffic_lights(town: Optional[str]) -> Dict[str, List[List[Any]]]:
    """Loads the lane positions where the CARLA leaderboard scores each traffic light of a town map.

    :param town: Town name, i.e. the OpenDRIVE file name without suffixes.
    :return: (road id, lane id, s) positions per OpenDRIVE signal id (see _CARLA_LIGHTS_FILE), empty for other maps.
    """
    return {str(signal): ends for signal, ends in json.loads(_CARLA_LIGHTS_FILE.read_text()).get(town, [])}


def load_stop_signs(town: Optional[str]) -> Optional[List[List[Any]]]:
    """Loads the stop and yield signs CARLA places on a town map.

    :param town: Town name, i.e. the OpenDRIVE file name without suffixes.
    :return: Signs (see _CARLA_SIGNS_FILE), None for maps without exported signs.
    """
    return json.loads(_CARLA_SIGNS_FILE.read_text()).get(town)
