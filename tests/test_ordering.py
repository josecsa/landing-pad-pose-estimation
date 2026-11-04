import numpy as np
import pytest

from landing_pad_pose.ordering import order_markers
from tests.conftest import look_at, projected

POSES = [
    ((0.2, -0.3, 1.8), (0, 1, 0)),
    ((0.2, -0.3, 1.8), (1, 0, 0)),
    ((-0.2, 0.1, 1.2), (0, -1, 0)),
    ((0.0, -0.4, 2.0), (-1, 0, 0)),
    ((0.3, 0.3, 1.6), (1, 1, 0)),  # pad rotated 45 deg in the image: vertical diagonal
    ((-1.0, -1.5, 4.0), (0, 1, 0)),  # far and oblique, like the end of the flight
]


@pytest.mark.parametrize("cam_pos, up", POSES)
def test_recovers_pad_order_from_shuffled_points(camera, cam_pos, up):
    truth = np.round(projected(camera, *look_at(cam_pos, up=up)))
    shuffled = np.random.default_rng(1).permutation(truth)
    matched = order_markers(shuffled)
    assert matched is not None
    np.testing.assert_array_equal(matched, truth)


def test_ignores_a_stray_blob(camera):
    truth = np.round(projected(camera, *look_at((0.2, -0.3, 1.8))))
    points = np.vstack([truth, [[100.0, 900.0]]])
    np.testing.assert_array_equal(order_markers(points), truth)


def test_too_few_markers(camera):
    truth = np.round(projected(camera, *look_at((0.2, -0.3, 1.8))))
    assert order_markers(truth[:7]) is None


def test_mirrored_layout_is_not_mislabelled(camera):
    """The pad is symmetric about its y axis; a mirror-image labelling would put the camera
    under the pad. The matched points must reproduce the real projection, never the mirror."""
    truth = np.round(projected(camera, *look_at((0.4, 0.2, 2.2), up=(0, -1, 0))))
    matched = order_markers(truth)
    np.testing.assert_array_equal(matched, truth)
