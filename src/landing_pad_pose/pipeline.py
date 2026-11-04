"""Frame -> markers -> matched pad points -> pose."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from landing_pad_pose.ordering import order_markers
from landing_pad_pose.pose import Camera, Pose, estimate_pose, reprojection_error
from landing_pad_pose.segmentation import marker_centroids, marker_mask

MAX_REPROJECTION_PX = 5.0  # poses worse than this are almost always a wrong marker match


@dataclass
class FrameResult:
    markers: np.ndarray  # all detected centroids (N, 2)
    matched: np.ndarray | None  # 11 points in pad order, or None
    pose: Pose | None
    reprojection_px: float | None


def process_frame(
    frame_bgr: np.ndarray, camera: Camera, max_reprojection_px: float | None = MAX_REPROJECTION_PX
) -> FrameResult:
    """Detect, match and solve one frame. A pose whose RMS reprojection error exceeds
    `max_reprojection_px` is rejected (matched points are kept for drawing)."""
    markers, _ = marker_centroids(marker_mask(frame_bgr))
    matched = order_markers(markers)
    pose = estimate_pose(matched, camera) if matched is not None else None
    err = reprojection_error(matched, pose, camera) if pose is not None else None
    if err is not None and max_reprojection_px is not None and err > max_reprojection_px:
        pose = None
    return FrameResult(markers, matched, pose, err)


def draw(frame_bgr: np.ndarray, result: FrameResult, camera: Camera, axis_len=0.3) -> np.ndarray:
    out = frame_bgr.copy()
    for x, y in result.markers.astype(int):
        cv2.circle(out, (int(x), int(y)), 6, (255, 255, 255), 2)
    if result.matched is not None:
        for i, (x, y) in enumerate(result.matched.astype(int)):
            cv2.putText(out, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 0), 2, cv2.LINE_AA)  # fmt: skip
    if result.pose is not None:
        cv2.drawFrameAxes(out, camera.matrix, camera.dist, result.pose.rvec, result.pose.tvec,
                          axis_len, 4)  # fmt: skip
        x, y, z = result.pose.camera_position
        text = f"camera @ pad: x {x:+.2f}  y {y:+.2f}  z {z:+.2f} m"
        cv2.putText(out, text, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2,
                    cv2.LINE_AA)  # fmt: skip
    return out
