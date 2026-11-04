"""Small 2D geometry helpers."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.linear_model import LinearRegression, RANSACRegressor


def point_segment_distance(a, b, p) -> float:
    """Distance from point p to the segment ab."""
    a, b, p = (np.asarray(v, dtype=np.float64) for v in (a, b, p))
    if np.array_equal(a, p) or np.array_equal(b, p):
        return 0.0
    ab, ap, bp = b - a, p - a, p - b
    if np.dot(ap, ab) < 0:
        return float(np.linalg.norm(ap))
    if np.dot(bp, -ab) < 0:
        return float(np.linalg.norm(bp))
    return float(abs(ab[0] * ap[1] - ab[1] * ap[0]) / np.linalg.norm(ab))


def _ransac_fit(x: np.ndarray, y: np.ndarray, seed: int, threshold: float) -> np.ndarray | None:
    ransac = RANSACRegressor(
        LinearRegression(),
        min_samples=3,
        max_trials=100,
        loss="absolute_error",
        random_state=seed,
        residual_threshold=threshold,
    )
    with warnings.catch_warnings():
        # RANSAC scores candidate lines with R^2, which warns on tiny inlier sets
        warnings.simplefilter("ignore")
        try:
            ransac.fit(x, y)
        except ValueError:
            return None
    return ransac.inlier_mask_


def ransac_line_inliers(
    points: np.ndarray, seed: int = 5, threshold: float = 5.0
) -> np.ndarray | None:
    """Boolean inlier mask of the dominant straight line through `points`, or None when
    RANSAC finds no consensus. The line is fitted as y(x) and as x(y), and the fit with more
    inliers wins, so steep and vertical lines are found as well as flat ones."""
    fits = [
        _ransac_fit(points[:, :1], points[:, 1:], seed, threshold),
        _ransac_fit(points[:, 1:], points[:, :1], seed, threshold),
    ]
    fits = [m for m in fits if m is not None]
    if not fits:
        return None
    return max(fits, key=lambda m: int(m.sum()))  # ties keep y(x)


def segment_intersection(p1, p2, q1, q2):
    """Intersection point of segments p1p2 and q1q2, or None if they do not cross."""
    p1, p2, q1, q2 = (np.asarray(v, dtype=np.float64) for v in (p1, p2, q1, q2))
    r, s = p2 - p1, q2 - q1
    denom = r[0] * s[1] - r[1] * s[0]
    if denom == 0:
        return None
    qp = q1 - p1
    t = (qp[0] * s[1] - qp[1] * s[0]) / denom
    u = (qp[0] * r[1] - qp[1] * r[0]) / denom
    if 0 <= t <= 1 and 0 <= u <= 1:
        return p1 + t * r
    return None
