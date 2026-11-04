import cv2
import numpy as np
import pytest

from landing_pad_pose.ordering import PAD_MARKERS_3D
from landing_pad_pose.pose import Camera

W, H = 1920, 1080


@pytest.fixture
def camera() -> Camera:
    return Camera.from_yaml("configs/camera.yaml")


def look_at(cam_pos, target=(0, 0, 0), up=(0, 1, 0)):
    """rvec, tvec of a camera at `cam_pos` (pad frame) looking at `target`."""
    c, t = np.asarray(cam_pos, float), np.asarray(target, float)
    z = t - c
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R = np.stack([x, y, z])  # rows: camera axes in pad frame
    return cv2.Rodrigues(R)[0], (-R @ c).reshape(3, 1)


def render_pad(camera: Camera, rvec, tvec, radius=9, colour=(0, 0, 255)) -> np.ndarray:
    """Black frame with the 11 markers drawn as filled discs at their projections."""
    img = np.zeros((H, W, 3), np.uint8)
    pts, _ = cv2.projectPoints(PAD_MARKERS_3D, rvec, tvec, camera.matrix, camera.dist)
    for x, y in pts.reshape(-1, 2):
        cv2.circle(img, (int(round(x)), int(round(y))), radius, colour, -1)
    return img


def projected(camera: Camera, rvec, tvec) -> np.ndarray:
    pts, _ = cv2.projectPoints(PAD_MARKERS_3D, rvec, tvec, camera.matrix, camera.dist)
    return pts.reshape(-1, 2)
