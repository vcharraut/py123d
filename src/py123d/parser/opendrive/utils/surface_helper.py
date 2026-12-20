import json
from pathlib import Path
from typing import Any, Callable, Dict, Final, Iterator, List, Optional, Set, Tuple, Type

import numpy as np
import numpy.typing as npt
import shapely
from scipy.spatial import cKDTree

from py123d.datatypes import (
    BaseMapObject,
    Carpark,
    GenericDrivable,
    Intersection,
    IntersectionType,
    RoadEdge,
    RoadEdgeType,
    Shoulder,
    Walkway,
)
from py123d.geometry.polyline import Polyline3D
from py123d.parser.opendrive.utils.collection import KERB_MAX_WIDTH
from py123d.parser.utils.map_utils.road_edge.road_edge_2d_utils import split_line_geometry_by_max_length

_SURFACE_TYPES: Final[Dict[str, Type[BaseMapObject]]] = {
    "parking": Carpark,
    "shoulder": Shoulder,
    "border": GenericDrivable,
    "bidirectional": GenericDrivable,
    "restricted": GenericDrivable,
    "sidewalk": Walkway,
}
_KEEP_HOLE_RADIUS: Final[float] = 12.0  # [m], larger holes in the road surface are off-road areas (blocks, roundabouts)
_ISLAND_CURB_FRACTION: Final[float] = 0.05  # holes with this much curb on their boundary are raised islands ...
_ISLAND_MIN_RADIUS: Final[float] = 1.0  # [m] ... unless they are thin slivers
_LAYER_DZ: Final[float] = 1.0  # [m], touching surfaces with larger height difference are on different layers
_MAX_ROAD_EDGE_LENGTH: Final[float] = 100.0  # [m]
_CLOSING: Final[float] = 0.05  # [m], closes slits between adjacent lanes
_GAP_CLOSING: Final[float] = 0.5  # [m]
_MIN_POCKET_AREA: Final[float] = 0.01  # [m^2], smaller kerb pockets are cracks between consecutive kerbs
_SEAL: Final[float] = 0.001  # [m]
_MIN_WALKWAY_ON_ROAD: Final[float] = 1.0  # [m^2], walkways overlapping the road more are clipped, smaller pieces go
_ISLAND_KERB_FRACTION: Final[float] = 0.9  # kerb pockets with this much kerb on their boundary are raised islands
# NOTE: Smaller disconnected road surface pieces are dropped (and thin ones without driving lanes).
_MIN_SURFACE_AREA: Final[float] = 10.0  # [m^2]
# NOTE: Exported from CARLA 0.9.16 (scripts/opendrive_parity/export_junction_pavement.py,
# junction_pavement_to_json.py): the road mesh reached from the lanes of every junction without a kerb, up to 5 m
# around them, as [height, exterior, hole, ...] with (x, y) rings in the OpenDRIVE frame. CARLA paves a junction as wide
# as the roads entering it, where the junction roads of the OpenDRIVE file often have no shoulder lane, and paves merge
# gores.
_JUNCTION_PAVEMENT_FILE: Final[Path] = Path(__file__).parents[1] / "carla_maps" / "junction_pavement.json"
_MIN_PAVEMENT_WIDTH: Final[float] = 0.3  # [m], narrower pavement beyond the lanes is within the export's accuracy
_BARRIER_WIDTH: Final[float] = 0.8  # [m], foot of a Jersey barrier, ray-cast in CARLA 1.0 Town13
_EDGE_HEIGHT_REACH: Final[float] = 0.5  # [m], lane vertices this close to a road edge give its height
_EDGE_HEIGHT_TOLERANCE: Final[float] = 0.05  # [m]
_SEAM_STEP: Final[float] = 0.5  # [m], spacing of the seam tests along a road edge
_SEAM_PROBE: Final[float] = 0.05  # [m], how far beyond a road edge the other layer is looked for


def load_junction_pavement(town: Optional[str]) -> Optional[List[Tuple[float, shapely.Polygon]]]:
    """Loads the pavement CARLA has around the junctions of a town map.

    :param town: Town name, i.e. the OpenDRIVE file name without suffixes.
    :return: (height, pavement polygon) per paved area (see _JUNCTION_PAVEMENT_FILE), None for maps without export.
    """
    rows = json.loads(_JUNCTION_PAVEMENT_FILE.read_text()).get(town)
    return None if rows is None else [(z, shapely.Polygon(rings[0], rings[1:])) for z, *rings in rows]


def _restore_hills(
    line: npt.NDArray[np.float64], vertices: npt.NDArray[np.float64], tree: shapely.STRtree
) -> npt.NDArray[np.float64]:
    """Puts the lane vertices back whose height a road edge misses: 2D buffers and unions drop collinear vertices.

    :param line: (n, 3) road edge.
    :param vertices: (m, 3) lane vertices.
    :param tree: Tree of the lane vertices.
    :return: Road edge with the missing vertices.
    """
    segments = shapely.linestrings(np.stack([line[:-1, :2], line[1:, :2]], axis=1))
    i, j = tree.query(segments, predicate="dwithin", distance=_EDGE_HEIGHT_REACH)
    along = shapely.line_locate_point(segments[i], tree.geometries[j], normalized=True)
    missed = np.abs(line[i, 2] + along * (line[i + 1, 2] - line[i, 2]) - vertices[j, 2]) > _EDGE_HEIGHT_TOLERANCE
    inner = missed & (along > 0.0) & (along < 1.0)
    order = np.lexsort([along[inner], i[inner]])
    i, j, along = i[inner][order], j[inner][order], along[inner][order, None]
    xy = line[i, :2] + along * (line[i + 1, :2] - line[i, :2])
    return np.insert(line, i + 1, np.column_stack([xy, vertices[j, 2]]), axis=0)


def _cut_seams(
    line: npt.NDArray[np.float64],
    other: shapely.Geometry,
    other_height: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    upper: bool,
) -> List[npt.NDArray[np.float64]]:
    """Splits the ring of a layer's road surface into its road edges: the runs that are no seam with the other layer.

    A seam has the other layer, at about the same height, just beyond the ring (the surface lies on the right of its
    rings). Where both layers share an outer boundary, the upper layer leaves the edge to the ground-level layer.
    Segments are tested every _SEAM_STEP and split where the result changes.

    :param line: (n, 3) closed ring of the layer, oriented with the surface on its right.
    :param other: Road surface of the other layer.
    :param other_height: Height of the other layer at (m, 2) points.
    :param upper: Whether the ring belongs to the upper layer.
    :return: (k, 3) road edges.
    """
    if other.is_empty:
        return [line]
    start, step = line[:-1], np.diff(line, axis=0)
    length = np.linalg.norm(step[:, :2], axis=1)
    count = np.maximum(np.ceil(length / _SEAM_STEP), 1).astype(int)
    segment = np.repeat(np.arange(len(step)), count)
    index = np.arange(len(segment)) - np.repeat(np.cumsum(count) - count, count)
    points = start[segment] + ((index + 0.5) / count[segment])[:, None] * step[segment]
    direction = step[segment, :2] / np.maximum(length[segment], 1e-9)[:, None]
    beyond = points[:, :2] + _SEAM_PROBE * np.column_stack([-direction[:, 1], direction[:, 0]])
    level = np.abs(other_height(points[:, :2])[:, 2] - points[:, 2]) < _LAYER_DZ
    seam = level & shapely.contains_xy(other, beyond[:, 0], beyond[:, 1])
    if upper:
        seam |= level & (shapely.distance(other.boundary, shapely.points(points[:, :2])) < 0.01)
    # NOTE: Where the result changes within a segment, the segment is split: each piece has one result.
    within = np.flatnonzero((np.diff(seam) != 0) & (np.diff(segment) == 0))
    cuts = start[segment[within]] + ((index[within] + 1) / count[segment[within]])[:, None] * step[segment[within]]
    line = np.insert(line, segment[within] + 1, cuts, axis=0)
    seam = seam[np.union1d(np.flatnonzero(index == 0), within + 1)]
    ends = np.flatnonzero(np.diff(np.concatenate([[1], seam, [1]])))
    return [line[a : b + 1] for a, b in zip(ends[::2], ends[1::2]) if b > a]


def iter_road_surfaces(
    roads: Dict[int, Dict[str, Any]],
    lanes: Dict[str, Dict[str, Any]],
    raised: Set[str],
    curb_lanes: Set[str],
    curbs: List[shapely.LineString],
    groups: Dict[str, List[str]],
    pavement: List[Tuple[float, shapely.Polygon]],
    barriers: List[npt.NDArray[np.float64]],
) -> Iterator[BaseMapObject]:
    """Yields walkways, other lane surfaces, road edges, generic drivables and intersections.

    The road surface is made of all lanes but sidewalks, raised medians/islands and narrow junction "none" lanes next
    to the reference line (curb strips, checked against CARLA renders). Surfaces above others (bridges) form an upper
    layer. Holes are filled (junction gaps, slivers) unless they are large off-road areas, contain sidewalks or raised
    lanes, or are curbed islands. CARLA's junction pavement widens the surface where it reaches beyond the lanes. Median
    barriers cut it.

    :param roads: Parsed roads, keyed by id.
    :param lanes: Lanes, keyed by lane id (see collect_lanes).
    :param raised: Ids of raised lanes.
    :param curb_lanes: Ids of curb lanes.
    :param curbs: 2D curb lines (see iter_road_lines).
    :param groups: Lane ids per lane group id (see iter_lanes_and_lane_groups).
    :param pavement: CARLA junction pavement (see load_junction_pavement).
    :param barriers: Centre lines of the median barriers (see collect_median_barriers).
    """

    def is_curb_strip(lane: Dict[str, Any]) -> bool:
        return (
            lane["type"] == "none"
            and lane["junction"] != -1
            and abs(lane["id"]) == 1
            and np.max(np.linalg.norm(lane["outer"][:, :2] - lane["inner"][:, :2], axis=1)) <= 1.0
        )

    surface_keys = [
        k
        for k, lane in lanes.items()
        if lane["type"] != "sidewalk" and k not in raised and not is_curb_strip(lane) and len(lane["inner"]) > 1
    ]
    outline_of = lambda lane: shapely.Polygon(np.vstack([lane["inner"], lane["outer"][::-1]]))
    surfaces = [outline_of(lanes[k]) for k in surface_keys]
    surfaces = [
        p if p.is_valid else max(shapely.get_parts(shapely.make_valid(p)), key=lambda q: q.area) for p in surfaces
    ]
    blocking = shapely.STRtree(
        [
            shapely.force_2d(outline_of(lane))
            for k, lane in lanes.items()
            if (lane["type"] == "sidewalk" or (k in raised and k not in curb_lanes)) and len(lane["inner"]) > 1
        ]
    )
    blocking_area = shapely.union_all(shapely.make_valid(blocking.geometries))
    kerb_area = shapely.union_all(
        [
            shapely.force_2d(outline_of(lanes[k])).buffer(0)
            for k in curb_lanes
            if lanes[k]["type"] != "sidewalk" and len(lanes[k]["inner"]) > 1
        ]
    )
    kerb_zone = kerb_area.buffer(0.02)
    curb_zone = shapely.union_all(shapely.buffer(curbs, 0.2))
    junction_zone = shapely.union_all(
        shapely.buffer([shapely.force_2d(p) for k, p in zip(surface_keys, surfaces) if lanes[k]["junction"] != -1], 0.2)
    )

    def keep(hole: shapely.Polygon) -> bool:
        radius = shapely.maximum_inscribed_circle(hole, 0.1).length
        curbed = hole.exterior.intersection(curb_zone).length >= _ISLAND_CURB_FRACTION * hole.exterior.length
        blocked = len(blocking.query(hole.buffer(-0.1), predicate="intersects")) > 0
        # NOTE: Holes enclosed by regular roads (not junction gaps) are islands, e.g. roundabout centres.
        in_junction = hole.exterior.intersection(junction_zone).length >= 0.5 * hole.exterior.length
        return radius >= _KEEP_HOLE_RADIUS or blocked or (radius >= _ISLAND_MIN_RADIUS and (curbed or not in_junction))

    def keep_pocket(pocket: shapely.Polygon) -> bool:
        # NOTE: Kerb pockets are road (junction corners, gore areas) unless kerbs enclose them (raised islands) or they
        # are large or blocked off-road areas (checked against CARLA renders).
        radius = shapely.maximum_inscribed_circle(pocket, 0.1).length
        blocked = len(blocking.query(pocket.buffer(-0.1), predicate="intersects")) > 0
        enclosed = pocket.exterior.intersection(kerb_zone).length >= _ISLAND_KERB_FRACTION * pocket.exterior.length
        return radius >= _KEEP_HOLE_RADIUS or blocked or (enclosed and keep(pocket))

    def z_near(polygon: shapely.Polygon, xy: npt.NDArray[np.float64]) -> float:
        coordinates = shapely.get_coordinates(polygon.exterior, include_z=True)
        return coordinates[np.argmin(np.linalg.norm(shapely.get_coordinates(polygon.exterior) - xy, axis=1)), 2]

    upper = set()
    for i, j in zip(*shapely.STRtree(surfaces).query(surfaces, predicate="overlaps")):
        overlap = shapely.intersection(surfaces[i], surfaces[j])
        if i < j and overlap.area > 0.5:
            c = np.array(overlap.centroid.coords[0][:2])
            dz = z_near(surfaces[i], c) - z_near(surfaces[j], c)
            if abs(dz) > _LAYER_DZ:
                upper.add(i if dz > 0 else j)

    def lifter(
        polygons: List[shapely.Polygon],
    ) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]]:
        # Heights come from the nearest lane vertex of the same layer.
        points = np.vstack(
            [shapely.get_coordinates(p.exterior, include_z=True) for p in polygons] or [np.zeros((0, 3))]
        )
        kd = cKDTree(points[:, :2]) if len(points) else None
        return lambda xy: np.column_stack([xy, points[kd.query(xy)[1], 2]])

    def closed_union(polygons: List[shapely.Polygon]) -> shapely.Geometry:
        union = shapely.union_all(shapely.force_2d(polygons), grid_size=0.001)
        return union.buffer(_CLOSING, join_style="mitre").buffer(-_CLOSING, join_style="mitre")

    driving_tree = shapely.STRtree(
        [
            shapely.force_2d(outline_of(lane)).buffer(-0.05)
            for lane in lanes.values()
            if lane["type"] == "driving" and len(lane["inner"]) > 1
        ]
    )

    def is_thin(piece: shapely.Polygon) -> bool:
        no_driving = not driving_tree.query(piece, predicate="intersects").size
        return no_driving and shapely.maximum_inscribed_circle(piece, 0.05).length < 1.0

    layers = ([s for n, s in enumerate(surfaces) if n not in upper], [surfaces[n] for n in upper])
    lifts = [lifter(layer) for layer in layers]
    vertices = [shapely.get_coordinates(layer, include_z=True) for layer in layers]
    vertex_trees = [shapely.STRtree(shapely.points(v[:, :2])) for v in vertices]
    # NOTE: A pavement polygon lies on the layer whose nearest lane is at its height.
    points = np.array([p.representative_point().coords[0] for _, p in pavement]).reshape(-1, 2)
    heights = np.array([z for z, _ in pavement])
    height_gaps = np.array(
        [
            np.abs(lift(points)[:, 2] - heights) if layer else np.full(len(points), np.inf)
            for layer, lift in zip(layers, lifts)
        ]
    )
    barrier_segments = np.concatenate([np.stack([b[:-1], b[1:]], axis=1) for b in barriers] or [np.zeros((0, 2, 3))])
    regions, fillers, dropped = [], [], []
    for n, (layer, lift) in enumerate(zip(layers, lifts)):
        parts = shapely.get_parts(closed_union(layer))
        # NOTE: Tiny pieces and thin pieces without any driving lane (shoulder rings around islands) are not road.
        small = [p for p in parts if p.area < _MIN_SURFACE_AREA or is_thin(p)]
        dropped += small
        union = shapely.union_all([p for p in parts if not any(p is q for q in small)])
        # NOTE: Gaps narrower than 2 * _GAP_CLOSING between road surfaces (junction wedges) are road, never over
        # sidewalks or raised lanes.
        gaps = union.buffer(_GAP_CLOSING, join_style="mitre").buffer(-_GAP_CLOSING, join_style="mitre")
        union = shapely.union_all([union, gaps.difference(blocking_area)])
        holes = [shapely.Polygon(r) for p in shapely.get_parts(union) for r in p.interiors]
        # NOTE: Ground-level holes containing kerbs are decided as kerb pockets (below).
        filled = [
            h for h in holes if not keep(h) and (regions or h.intersection(kerb_area).area <= _MIN_POCKET_AREA)
        ]
        region = shapely.union_all([union] + filled)
        if not regions:
            # NOTE: Kerb strips close the ground-level surface: pockets between kerb and lanes (junction corners, gore
            # areas) are holes as well, but not the cracks between consecutive kerbs. The kerbs themselves are no road.
            # A tiny closing seals the hairline leaks between kerb ends and lanes.
            closed = shapely.union_all([union, kerb_area], grid_size=0.001)
            closed = closed.buffer(_SEAL, join_style="mitre").buffer(-_SEAL, join_style="mitre")
            pockets = [shapely.Polygon(r) for p in shapely.get_parts(closed) for r in p.interiors]
            filled_area = shapely.union_all(filled)
            filled += [
                h
                for h in pockets
                if h.area > _MIN_POCKET_AREA
                and h.distance(kerb_area) < 0.01
                and not h.representative_point().within(filled_area)
                and not keep_pocket(h)
            ]
            # NOTE: Snapping closes the hairline slits between kerb pockets and lanes. Kerbs with road on both sides
            # (along filled gore areas) are road as well.
            region = closed_union([union] + filled)
            half = KERB_MAX_WIDTH / 2
            closing = region.buffer(half, join_style="mitre").buffer(-half, join_style="mitre")
            sandwiched = [p for p in shapely.get_parts(closing.intersection(kerb_area)) if p.geom_type == "Polygon"]
            filled += [p for p in sandwiched if shapely.maximum_inscribed_circle(p, 0.01).length > 0.1]
            region = closed_union([union] + filled)
        # NOTE: Pavement beyond the surface is road, over kerb and sidewalk lanes as well: CARLA has road there.
        on_layer = (height_gaps[n] < _LAYER_DZ) & (height_gaps[n] == height_gaps.min(axis=0))
        beyond = shapely.union_all([p for (_, p), use in zip(pavement, on_layer) if use]).difference(region)
        half = _MIN_PAVEMENT_WIDTH / 2
        wide = beyond.buffer(-half).buffer(half, join_style="mitre").intersection(beyond)
        paved = [p for p in shapely.get_parts(wide) if p.geom_type == "Polygon"]
        region = closed_union([region] + paved) if paved else region
        filled += paved
        fillers += [shapely.Polygon(lift(shapely.get_coordinates(f.exterior))) for f in filled]
        if layer and len(barrier_segments):
            # NOTE: A barrier can run over and under other roads: it only cuts the layer at its height.
            middles = barrier_segments.mean(axis=1)
            at_height = np.abs(lift(middles[:, :2])[:, 2] - middles[:, 2]) < _LAYER_DZ
            foot = shapely.line_merge(shapely.MultiLineString(list(barrier_segments[at_height, :, :2])))
            region = region.difference(foot.buffer(_BARRIER_WIDTH / 2, cap_style="flat", join_style="mitre"))
        regions.append(region)

    # Other lane types become outline-only surfaces (not raised and not part of a dropped surface piece). Sidewalks
    # and curb strips (the kerb between road edge and sidewalk) are walkways; adjacent ones of a section side merge.
    dropped = shapely.union_all(dropped)
    polygon_of = lambda lane: shapely.Polygon(np.vstack([lane["inner"], lane["outer"][::-1]])[:, :2]).buffer(0)
    is_walkway = lambda k: (lanes[k]["type"] == "sidewalk" or k in curb_lanes) and len(lanes[k]["inner"]) > 1
    walkway_keys = sorted(
        filter(is_walkway, lanes),
        key=lambda k: (lanes[k]["road"], lanes[k]["section"], np.sign(lanes[k]["id"]), abs(lanes[k]["id"])),
    )
    walkway_runs = []
    for key in walkway_keys:
        prev = lanes[walkway_runs[-1][-1]] if walkway_runs else None
        lane = lanes[key]
        prev_next = (prev["road"], prev["section"], prev["id"] + np.sign(lane["id"])) if prev else None
        if prev and prev_next == (lane["road"], lane["section"], lane["id"]):
            walkway_runs[-1].append(key)
        else:
            walkway_runs.append([key])
    road_area = shapely.union_all(regions)
    walkways, clipped = [], []
    for run in walkway_runs:
        first, last = lanes[run[0]], lanes[run[-1]]
        outline = np.vstack([first["inner"], last["outer"][::-1], first["inner"][:1]])
        polygon = shapely.make_valid(shapely.Polygon(outline[:, :2]))
        # NOTE: Junction sidewalk lanes crossing the carriageway are pedestrian crossings, not walkways.
        on_road = polygon.intersection(road_area).area
        if on_road > 0.5 * polygon.area:
            continue
        if on_road > _MIN_WALKWAY_ON_ROAD:
            clipped.append((run[0], outline, polygon))
            continue
        walkways.append(polygon)
        yield Walkway(object_id=run[0], outline=Polyline3D.from_array(outline))
    # NOTE: Kerbs running on into the carriageway (junction roads) are walkways off the road and other walkways only.
    covered = shapely.union_all([road_area] + walkways)
    for key, outline, polygon in clipped:
        lift = cKDTree(outline[:, :2])
        pieces = [p for p in shapely.get_parts(polygon.difference(covered)) if p.geom_type == "Polygon"]
        pieces = [
            p
            for p in pieces
            if p.area >= _MIN_WALKWAY_ON_ROAD and shapely.maximum_inscribed_circle(p, 0.01).length > 0.1
        ]
        for n, piece in enumerate(pieces):
            xy = shapely.get_coordinates(piece.exterior)
            piece_outline = np.column_stack([xy, outline[lift.query(xy)[1], 2]])
            yield Walkway(object_id=f"{key}_{n}", outline=Polyline3D.from_array(piece_outline))
    for key, lane in lanes.items():
        # NOTE: Parking lanes of junction roads cross the intersection: they are junction surface, no carparks.
        surface = (
            lane["type"] in _SURFACE_TYPES
            and key not in raised
            and not polygon_of(lane).representative_point().within(dropped)
            and not (lane["type"] == "parking" and lane["junction"] != -1)
        )
        if surface and not is_walkway(key) and len(lane["inner"]) > 1:
            outline = np.vstack([lane["inner"], lane["outer"][::-1], lane["inner"][:1]])
            yield _SURFACE_TYPES[lane["type"]](object_id=key, outline=Polyline3D.from_array(outline))

    # Road edges: boundaries of the filled surface of each layer, without the seams where layers join.
    runs = []
    for n, region in enumerate(regions):
        other = regions[1 - n]
        region = shapely.orient_polygons(region, exterior_cw=True)
        for ring in [r for p in shapely.get_parts(region) for r in [p.exterior, *p.interiors]]:
            coords = _restore_hills(lifts[n](shapely.get_coordinates(ring)), vertices[n], vertex_trees[n])
            runs += _cut_seams(coords, other, lifts[1 - n], n == 1)
    edges = shapely.line_merge(shapely.MultiLineString(runs), directed=True)
    edges = [e for e in shapely.get_parts(edges) if e.length > 0.05]
    for n, edge in enumerate(split_line_geometry_by_max_length(edges, _MAX_ROAD_EDGE_LENGTH)):
        yield RoadEdge(
            object_id=n, road_edge_type=RoadEdgeType.ROAD_EDGE_BOUNDARY, polyline=Polyline3D.from_linestring(edge)
        )

    # NOTE: Generic drivables cover the whole road surface: every road-level lane (driving, biking, parking and
    # shoulder lanes included, overlapping their Lane / Carpark / Shoulder) and the filled holes.
    for key in surface_keys:
        if _SURFACE_TYPES.get(lanes[key]["type"]) is not GenericDrivable:
            outline = np.vstack([lanes[key]["inner"], lanes[key]["outer"][::-1], lanes[key]["inner"][:1]])
            yield GenericDrivable(object_id=key, outline=Polyline3D.from_array(outline))
    for n, filler in enumerate(fillers):
        yield GenericDrivable(
            object_id=f"filler_{n}",
            outline=Polyline3D.from_array(shapely.get_coordinates(filler.exterior, include_z=True)),
        )

    # Intersections: outline of the union of all road-level lanes of the junction's connecting roads.
    by_junction = {}
    for key, polygon in zip(surface_keys, surfaces):
        if lanes[key]["junction"] != -1:
            by_junction.setdefault(lanes[key]["junction"], []).append(polygon)
    for junction_id, polygons in by_junction.items():
        group_ids = sorted({g for g in groups if roads[int(g.split("_")[0])]["junction"] == junction_id})
        if not group_ids:
            continue
        polygon = max(shapely.get_parts(closed_union(polygons)), key=lambda p: p.area)
        yield Intersection(
            object_id=junction_id,
            intersection_type=IntersectionType.DEFAULT,
            lane_group_ids=group_ids,
            outline=Polyline3D.from_array(lifter(polygons)(shapely.get_coordinates(polygon.exterior))),
        )
