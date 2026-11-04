"""Find the coloured markers of the landing pad in a frame.

The pad carries red and green markers. A frame is converted to HSV, both colour ranges are
thresholded, cleaned with morphology, and every remaining blob becomes one marker centroid.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class ColourRange:
    lower: tuple[int, int, int]
    upper: tuple[int, int, int]


# Tuned on the recorded flight videos (OpenCV HSV: H 0-179, S and V 0-255).
RED = ColourRange((0, 220, 35), (20, 255, 255))
GREEN = ColourRange((25, 50, 45), (70, 255, 255))


def marker_mask(frame_bgr: np.ndarray, colours=(RED, GREEN)) -> np.ndarray:
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = np.zeros(hsv.shape[:2], np.uint8)
    for c in colours:
        mask = mask + cv2.inRange(hsv, np.array(c.lower), np.array(c.upper))
    # close small gaps inside a marker, then drop isolated pixels
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, 1), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return mask


def marker_centroids(mask: np.ndarray) -> tuple[np.ndarray, list]:
    """Centroids (N, 2) as integer pixel coordinates, in OpenCV contour order.

    The order matters: the line fitting downstream is seeded by it, so it is kept exactly
    as `findContours` returns it.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    points = []
    for contour in contours:
        m = cv2.moments(contour)
        if cv2.contourArea(contour) > 0 and m["m00"] != 0:
            points.append((int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])))
    return np.array(points, dtype=np.float64).reshape(-1, 2), contours
