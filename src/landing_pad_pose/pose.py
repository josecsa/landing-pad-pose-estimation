"""Camera pose from the matched markers (Perspective-n-Point)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from landing_pad_pose.ordering import PAD_MARKERS_3D


@dataclass
class Camera:
    matrix: np.ndarray  # 3x3 intrinsics
    dist: np.ndarray  # distortion coefficients

    @classmethod
    def from_yaml(cls, path: Path) -> Camera:
        data = yaml.safe_load(Path(path).read_text())
        return cls(
            np.array(data["camera_matrix"], dtype=np.float64).reshape(3, 3),
            np.array(data.get("dist_coeffs", [0, 0, 0, 0, 0]), dtype=np.float64),
        )


@dataclass
class Pose:
    rvec: np.ndarray  # Rodrigues rotation, pad frame -> camera frame
    tvec: np.ndarray  # pad origin in camera frame (metres)

    @property
    def rotation(self) -> np.ndarray:
        return cv2.Rodrigues(self.rvec)[0]

    @property
    def camera_position(self) -> np.ndarray:
        """Camera centre expressed in the pad frame (metres)."""
        return (-self.rotation.T @ self.tvec).ravel()

    @property
    def distance(self) -> float:
        return float(np.linalg.norm(self.tvec))


def estimate_pose(image_points: np.ndarray, camera: Camera) -> Pose | None:
    ok, rvec, tvec = cv2.solvePnP(
        PAD_MARKERS_3D, image_points.astype(np.float64), camera.matrix, camera.dist
    )
    if not ok:
        return None
    return Pose(rvec, tvec)


def reprojection_error(image_points: np.ndarray, pose: Pose, camera: Camera) -> float:
    projected, _ = cv2.projectPoints(
        PAD_MARKERS_3D, pose.rvec, pose.tvec, camera.matrix, camera.dist
    )
    return float(np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - image_points) ** 2, axis=1))))
