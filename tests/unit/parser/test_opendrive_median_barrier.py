import io

import numpy as np
import pytest

from py123d.datatypes import RoadEdge
from py123d.parser.opendrive.opendrive_map_parser import iter_xodr_map_objects


def _road(road_id, hdg, z, lanes, objects=""):
    """A straight 200 m road through (100, 0), lanes are {id: type} of 3.5 m."""
    x, y = (0.0, 0.0) if hdg == 0.0 else (100.0, -100.0)
    side = lambda ids: "".join(
        f'<lane id="{i}" type="{lanes[i]}"><width sOffset="0" a="3.5" b="0" c="0" d="0"/></lane>' for i in ids
    )
    return f"""<road id="{road_id}" length="200" junction="-1">
      <planView><geometry s="0" x="{x}" y="{y}" hdg="{hdg}" length="200"><line/></geometry></planView>
      <elevationProfile><elevation s="0" a="{z}" b="0" c="0" d="0"/></elevationProfile>
      <lanes><laneSection s="0">
        <left>{side(sorted((i for i in lanes if i > 0), reverse=True))}</left>
        <center><lane id="0" type="none"/></center>
        <right>{side(sorted((i for i in lanes if i < 0), reverse=True))}</right>
      </laneSection></lanes><objects>{objects}</objects></road>"""


# As RoadRunner writes it: the corners are relative to the object's own pose, here turned by 180 degrees
BARRIER = """<object id="1" name="JerseyBarrier" s="100" t="3.5" zOffset="0" hdg="3.141592653589793" type="-1">
  <outline><cornerLocal u="100" v="0" z="0" height="1.4"/><cornerLocal u="0" v="0" z="0" height="1.4"/>
  <cornerLocal u="-100" v="0" z="0" height="1.4"/></outline></object>"""
HIGHWAY = {-2: "shoulder", -1: "driving", 1: "shoulder", 2: "shoulder", 3: "driving", 4: "shoulder"}


def _edges(*roads):
    xodr = f"<OpenDRIVE><header/>{''.join(roads)}</OpenDRIVE>"
    objects = iter_xodr_map_objects(io.BytesIO(xodr.encode()))
    return [o.polyline.array for o in objects if isinstance(o, RoadEdge)]


def _faces(edges):
    """Edge segments on the two faces of the barrier, the border of the shoulders at y = 3.5."""
    segments = np.concatenate([np.stack([e[:-1], e[1:]], axis=1) for e in edges])
    middle = segments.mean(axis=1)
    return segments[(np.abs(np.abs(middle[:, 1] - 3.5) - 0.4) < 0.01) & (np.abs(middle[:, 0] - 100.0) < 100.0)]


def test_a_barrier_puts_road_edges_on_both_its_faces():
    faces = _faces(_edges(_road(1, 0.0, 0.0, HIGHWAY, BARRIER)))

    for above in (False, True):
        face = faces[(faces[:, :, 1].mean(axis=1) > 3.5) == above]
        step = np.diff(face[:, :, 0], axis=1)
        assert np.abs(step).sum() == pytest.approx(200.0, abs=0.1)
        assert np.all(step < 0 if above else step > 0)  # the road is on the right of its edges


def test_a_paved_median_without_barrier_stays_open():
    """CARLA Town04 has the lanes of Town13's highways, but no barrier between the shoulders."""
    assert len(_faces(_edges(_road(1, 0.0, 0.0, HIGHWAY)))) == 0


def test_a_barrier_does_not_cut_the_road_above_it():
    bridge = _road(2, np.pi / 2, 8.0, {-1: "driving", 1: "driving"})

    edges = _edges(_road(1, 0.0, 0.0, HIGHWAY, BARRIER), bridge)

    assert np.allclose(_faces(edges)[:, :, 2], 0.0)
