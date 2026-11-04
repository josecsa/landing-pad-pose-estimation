import numpy as np
import pytest

from landing_pad_pose.pipeline import process_frame
from landing_pad_pose.segmentation import marker_centroids, marker_mask
from tests.conftest import look_at, projected, render_pad


@pytest.mark.parametrize("colour", [(0, 0, 255), (0, 255, 0)])  # red and green markers
def test_segmentation_finds_every_marker(camera, colour):
    rvec, tvec = look_at((0.1, -0.2, 1.5))
    centroids, _ = marker_centroids(marker_mask(render_pad(camera, rvec, tvec, colour=colour)))
    assert len(centroids) == 11
    truth = projected(camera, rvec, tvec)
    nearest = np.min(np.linalg.norm(centroids[:, None] - truth[None], axis=2), axis=0)
    assert nearest.max() < 2.0  # disc drawn at a rounded pixel, centroid is integer


@pytest.mark.parametrize(
    "cam_pos, up, radius",
    [
        ((0.2, -0.3, 1.8), (0, 1, 0), 9),
        ((0.3, 0.3, 1.6), (1, 1, 0), 9),
        ((-0.6, -0.9, 3.0), (1, 0, 0), 4),  # far away: markers shrink
    ],
)
def test_end_to_end_recovers_camera_position(camera, cam_pos, up, radius):
    frame = render_pad(camera, *look_at(cam_pos, up=up), radius=radius)
    result = process_frame(frame, camera)
    assert result.pose is not None
    np.testing.assert_allclose(result.pose.camera_position, cam_pos, atol=0.03)
    assert result.reprojection_px < 1.5


def test_reprojection_gate_rejects_pose(camera):
    frame = render_pad(camera, *look_at((0.2, -0.3, 1.8)))
    result = process_frame(frame, camera, max_reprojection_px=0.0)
    assert result.matched is not None and result.pose is None


def test_empty_frame(camera):
    result = process_frame(np.zeros((1080, 1920, 3), np.uint8), camera)
    assert result.pose is None and len(result.markers) == 0
