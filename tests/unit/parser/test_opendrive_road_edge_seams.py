import numpy as np
import pytest
import shapely

from py123d.parser.opendrive.utils.surface_helper import _cut_seams

# Clockwise, so the surface is on the right: the ground-level road is the square (0, 0) - (10, 10).
GROUND = np.array([[0.0, 0.0, 0.0], [0.0, 10.0, 0.0], [10.0, 10.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
FLAT = lambda xy: np.column_stack([xy, np.zeros(len(xy))])


def _length(runs):
    return sum(np.linalg.norm(np.diff(run[:, :2], axis=0), axis=1).sum() for run in runs)


def test_layers_with_a_shared_outer_boundary_keep_it_once():
    """CARLA Town04: a junction's pavement on the upper layer runs along the ground-level highway's outer edge."""
    upper = shapely.box(0.0, 0.0, 10.0, 4.0)
    ring = np.array([[0.0, 0.0, 0.0], [0.0, 4.0, 0.0], [10.0, 4.0, 0.0], [10.0, 0.0, 0.0], [0.0, 0.0, 0.0]])

    assert _length(_cut_seams(GROUND, upper, FLAT, upper=False)) == pytest.approx(40.0)
    assert _cut_seams(ring, shapely.box(0.0, 0.0, 10.0, 10.0), FLAT, upper=True) == []


def test_a_seam_between_layers_is_no_road_edge():
    runs = _cut_seams(GROUND, shapely.box(10.0, 0.0, 20.0, 10.0), FLAT, upper=False)

    assert _length(runs) == pytest.approx(30.0)
    assert not any(np.allclose(run[:, 0], 10.0) for run in runs)


def test_a_seam_along_part_of_a_segment_cuts_only_that_part():
    """The bottom side is one 10 m segment; the other layer joins it from x = 4 on."""
    runs = _cut_seams(GROUND, shapely.box(4.0, -4.0, 10.0, 0.0), FLAT, upper=False)

    assert _length(runs) == pytest.approx(34.0)


def test_another_layer_far_above_is_no_seam():
    runs = _cut_seams(GROUND, shapely.box(10.0, 0.0, 20.0, 10.0), lambda xy: FLAT(xy) + [0.0, 0.0, 5.0], upper=False)

    assert _length(runs) == pytest.approx(40.0)
