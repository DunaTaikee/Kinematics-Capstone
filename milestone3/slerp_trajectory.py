import numpy as np
from milestone3.trajectory import trapezoidal_profile


def matrix_to_quaternion(R):
    # Convert a rotation matrix to a unit quaternion (w, x, y, z).
    trace = np.trace(R)
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def quaternion_to_matrix(q):
    # Convert a quaternion (w, x, y, z) to a rotation matrix.
    w, x, y, z = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def quaternion_slerp(q0, q1, s):
    # Spherically interpolate between two quaternions, taking the shorter way around.
    dot = q0 @ q1
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(dot, 1.0)
    if dot > 0.9995:
        q = q0 + s * (q1 - q0)
        return q / np.linalg.norm(q)
    omega = np.arccos(dot)
    return (np.sin((1.0 - s) * omega) * q0 + np.sin(s * omega) * q1) / np.sin(omega)


def slerp_trajectory(position, R_start, R_end, duration, rate=100):
    # Plan a ramped orientation trajectory between two rotations while holding the position fixed.
    position = np.asarray(position, dtype=float)
    times, s, s_dot = trapezoidal_profile(duration, rate)
    q0 = matrix_to_quaternion(R_start)
    q1 = matrix_to_quaternion(R_end)
    poses = []
    for si in s:
        T = np.eye(4)
        T[:3, :3] = quaternion_to_matrix(quaternion_slerp(q0, q1, si))
        T[:3, 3] = position
        poses.append(T)
    total_angle = 2.0 * np.arccos(min(1.0, abs(q0 @ q1)))
    return times, np.array(poses), s * total_angle, s_dot * total_angle