"""Match detected marker centroids to the 11 known markers of the pad.

Layout of the pad (metres, pad frame, z = 0):

                 (0, .44)
    (-.44, .44)     .      (.44, .44)
              \\     .     /
         (-.1, .1)  (0,.1)  (.1, .1)
                  \\  .  /
                   (0, 0)
                  /     \\
        (-.1,-.1)         (.1,-.1)
              /               \\
    (-.44,-.44)               (.44,-.44)

Nine markers sit on the two diagonals and two more on the +y half-axis, which tells the
orientation apart. Matching works in image space:

1. RANSAC finds the first diagonal, then a second RANSAC on the remaining points finds the
   other one. Their crossing gives the centre marker.
2. Of the leftover markers, the two that lie on one ray from the centre are the orientation
   markers (inner and outer by distance to the centre). That ray is the pad's +y axis.
3. Each diagonal end is labelled by its quadrant relative to that axis (ahead/behind, and
   which side via the sign of a 2D cross product); its neighbour on the diagonal is the
   matching inner marker.
"""

from __future__ import annotations

import numpy as np

from landing_pad_pose.geometry import (
    point_segment_distance,
    ransac_line_inliers,
    segment_intersection,
)

PAD_MARKERS_3D = np.array(
    [
        (0, 0, 0),
        (0.44, 0.44, 0),
        (0, 0.44, 0),
        (-0.44, 0.44, 0),
        (0.10, 0.10, 0),
        (0, 0.10, 0),
        (-0.10, 0.10, 0),
        (0.10, -0.10, 0),
        (-0.10, -0.10, 0),
        (0.44, -0.44, 0),
        (-0.44, -0.44, 0),
    ],
    dtype=np.float64,
)

MIN_MARKERS = 8  # fewer than this and the two diagonals cannot be separated
ON_RAY_TOLERANCE = 20  # px, how far the inner orientation marker may sit off the centre->outer ray


def _cross(u: np.ndarray, v: np.ndarray) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


def _sorted_along(points: np.ndarray) -> np.ndarray:
    """Sort collinear points by their position along the line they span."""
    d = points[-1] - points[0]
    return points[np.argsort((points - points[0]) @ d, kind="stable")]


def _orientation_pair(centre: np.ndarray, leftovers: np.ndarray):
    """(near, far) leftover markers that lie on one ray from the centre, or None."""
    best, best_dist = None, ON_RAY_TOLERANCE
    for i in range(len(leftovers)):
        for j in range(len(leftovers)):
            if i == j:
                continue
            near, far = leftovers[i], leftovers[j]
            if np.linalg.norm(near - centre) >= np.linalg.norm(far - centre):
                continue
            off_ray = point_segment_distance(centre, far, near)
            if off_ray < best_dist:
                best, best_dist = (near, far), off_ray
    return best


def order_markers(points: np.ndarray) -> np.ndarray | None:
    """Return the 11 image points in PAD_MARKERS_3D order, or None if the pad is not found."""
    if len(points) < MIN_MARKERS:
        return None

    # 1. two diagonals and the centre
    in_a = ransac_line_inliers(points)
    if in_a is None:
        return None
    diag_a, rest = points[in_a], points[~in_a]
    if len(rest) < 3:
        return None
    in_b = ransac_line_inliers(rest)
    if in_b is None:
        return None
    diag_b, leftovers = rest[in_b], rest[~in_b]
    if len(diag_a) < 4 or len(diag_b) < 4 or len(leftovers) < 2:
        return None
    diag_a, diag_b = _sorted_along(diag_a), _sorted_along(diag_b)

    crossing = segment_intersection(diag_a[0], diag_a[-1], diag_b[0], diag_b[-1])
    if crossing is None:
        return None
    centre = points[int(np.argmin(np.sum((points - crossing) ** 2, axis=1)))]

    # 2. orientation markers: the two leftovers on one ray from the centre (pad +y axis)
    pair = _orientation_pair(centre, leftovers)
    if pair is None:
        return None
    near, far = pair
    up = far - centre

    # 3. label the diagonal ends by quadrant: +y if they lie ahead of the centre along the
    #    orientation ray, +x if they are on its positive side (pad seen from above, the
    #    image keeps its handedness). The inner marker is the end's neighbour on its diagonal.
    ends = [(diag[0], diag[1]) for diag in (diag_a, diag_b)]
    ends += [(diag[-1], diag[-2]) for diag in (diag_a, diag_b)]
    ends.sort(key=lambda e: -float((e[0] - centre) @ up))
    quadrant = {}
    for half, (first, second) in (("+y", ends[:2]), ("-y", ends[2:])):
        cf, cs = _cross(up, first[0] - centre), _cross(up, second[0] - centre)
        if cf * cs >= 0:  # both on the same side of the axis: not a valid pad
            return None
        plus_x, minus_x = (first, second) if cf > 0 else (second, first)
        quadrant["+x" + half], quadrant["-x" + half] = plus_x, minus_x

    pp, mp, pm, mm = (quadrant[k] for k in ("+x+y", "-x+y", "+x-y", "-x-y"))
    slots = [centre, pp[0], far, mp[0], pp[1], near, mp[1], pm[1], mm[1], pm[0], mm[0]]
    return np.array(slots, dtype=np.float64)
