import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from milestone3.trajectory import trapezoidal_profile


def slerp_trajectory(position, R_start, R_end,
                     duration, rate=100):
    """
    Generate a ramped orientation trajectory
    while keeping the position fixed.
    """
    position = np.asarray(position, dtype=float)

    times, s, s_dot = trapezoidal_profile(
        duration, rate
    )

    rotations = Rotation.from_matrix(
        np.array([R_start, R_end])
    )

    interpolator = Slerp([0.0, 1.0], rotations)

    R_trajectory = interpolator(s).as_matrix()

    poses = []

    for R in R_trajectory:
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = position
        poses.append(T)

    relative_rotation = (
        Rotation.from_matrix(R_end)
        * Rotation.from_matrix(R_start).inv()
    )

    total_angle = relative_rotation.magnitude()

    angular_position = s * total_angle
    angular_velocity = s_dot * total_angle

    return (
        times,
        np.array(poses),
        angular_position,
        angular_velocity,
    )