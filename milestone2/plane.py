# import time

# import numpy as np


# def fit_plane(points):
#     P = np.asarray(points, dtype=float)
#     if P.shape[0] < 3:
#         raise ValueError("Need at least 3 points")
#     c = P.mean(axis=0)
#     _, S, Vt = np.linalg.svd(P - c, full_matrices=False)
#     if S[1] < 0.05 * S[0]:
#         raise ValueError("Points are almost on a line")
#     n = Vt[-1]
#     d = n @ c
#     if d < 0:
#         n, d = -n, -d
#     return n, d


# def record_tip_points(detector, color, duration=3.0, rate=30):
#     points = []
#     t_end = time.time() + duration
#     while time.time() < t_end:
#         ends = detector.query(color)
#         if ends is not None:
#             ends = np.asarray(ends, dtype=float)
#             if points and np.linalg.norm(ends[1] - points[-1]) < np.linalg.norm(ends[0] - points[-1]):
#                 ends = ends[::-1]
#             points.append(ends[0])
#         time.sleep(1.0 / rate)
#     return np.array(points)

# def get_tip_point(detector, color):
#     result = detector.query(color)
#     if result is None:
#         return None
#     return np.asarray(result[0], dtype=float)

import time
from pathlib import Path

import numpy as np


SWEEP_FILE = Path(__file__).with_name("last_sweep.npy")


def svd_plane(P):
    # Fit a plane n @ x = d to the points with SVD, rejecting points that lie almost on a line.
    c = P.mean(axis=0)
    _, S, Vt = np.linalg.svd(P - c, full_matrices=False)
    if S[1] < 0.05 * S[0]:
        raise ValueError("Points are almost on a line; sweep in two directions")
    n = Vt[-1]
    d = n @ c
    if d < 0:
        n, d = -n, -d
    return n, d


def fit_plane(points, inlier_tol=0.015):
    # Fit a plane to the points, then refit using only the points within inlier_tol of the first fit.
    P = np.asarray(points, dtype=float)
    if P.shape[0] < 3:
        raise ValueError("Need at least 3 points")
    n, d = svd_plane(P)
    keep = np.abs(P @ n - d) < inlier_tol
    if keep.sum() >= max(10, len(P) // 2):
        n, d = svd_plane(P[keep])
    return n, d


def spread(track):
    # Return how far a track of points moves, as the sum of its two largest singular values.
    if len(track) < 3:
        return 0.0
    return float(np.linalg.svd(track - track.mean(axis=0), compute_uv=False)[:2].sum())


def record_tip_points(detector, color, duration=3.0, rate=30):
    # Record both saber ends for a few seconds and return the track of the end that moved more (the tip).
    track_a, track_b = [], []
    t_end = time.time() + duration
    while time.time() < t_end:
        ends = detector.query(color)
        if ends is not None:
            ends = np.asarray(ends, dtype=float)
            if track_a and np.linalg.norm(ends[1] - track_a[-1]) < np.linalg.norm(ends[0] - track_a[-1]):
                ends = ends[::-1]
            track_a.append(ends[0])
            track_b.append(ends[1])
        time.sleep(1.0 / rate)
    a = np.array(track_a)
    b = np.array(track_b)
    if len(a) == 0:
        return a
    np.save(SWEEP_FILE, np.stack([a, b], axis=1))
    spread_a, spread_b = spread(a), spread(b)
    print(f"Recorded {len(a)} frames; end movement {spread_a:.3f} m vs {spread_b:.3f} m")
    return a if spread_a >= spread_b else b


def get_tip_point(detector, color):
    # Return the first end the detector reports for the saber, or None if it is not seen.
    result = detector.query(color)
    if result is None:
        return None
    return np.asarray(result[0], dtype=float)