import numpy as np
import pytest

from landing_pad_pose.geometry import (
    point_segment_distance,
    ransac_line_inliers,
    segment_intersection,
)


def test_point_segment_distance():
    assert point_segment_distance((0, 0), (10, 0), (5, 3)) == pytest.approx(3)
    assert point_segment_distance((0, 0), (10, 0), (-4, 3)) == pytest.approx(5)  # past a
    assert point_segment_distance((0, 0), (10, 0), (13, 4)) == pytest.approx(5)  # past b
    assert point_segment_distance((0, 0), (10, 0), (10, 0)) == 0


def test_segment_intersection():
    np.testing.assert_allclose(segment_intersection((0, 0), (2, 2), (0, 2), (2, 0)), (1, 1))
    assert segment_intersection((0, 0), (1, 1), (0, 2), (1, 3)) is None  # parallel
    assert segment_intersection((0, 0), (1, 1), (3, 0), (2, 1)) is None  # segments too short


@pytest.mark.parametrize("vertical", [False, True])
def test_ransac_finds_line_among_outliers(vertical):
    rng = np.random.default_rng(0)
    t = np.linspace(0, 400, 6)
    line = np.stack([t, 0.5 * t + 100], axis=1)
    if vertical:
        line = np.stack([np.full_like(t, 300), t], axis=1)
    outliers = rng.uniform(0, 400, size=(4, 2)) + [500, 0]
    points = np.vstack([line, outliers])
    mask = ransac_line_inliers(points)
    assert mask is not None
    assert mask[:6].all() and not mask[6:].any()
