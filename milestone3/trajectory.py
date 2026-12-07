import numpy as np


def trapezoidal_profile(duration, rate=100):
    # Return times, progress s from 0 to 1, and its rate for a trapezoidal velocity profile.
    if duration <= 0 or rate <= 0:
        raise ValueError("Duration and rate must be positive")

    steps = int(np.ceil(duration * rate))
    times = np.linspace(0, duration, steps + 1)

    T = duration
    Ta = T / 3

    V = 1.0 / (T - Ta)
    A = V / Ta

    s = np.zeros(len(times))
    s_dot = np.zeros(len(times))

    for i, t in enumerate(times):

        # Acceleration
        if t < Ta:
            s[i] = 0.5 * A * t**2
            s_dot[i] = A * t

        # Constant velocity
        elif t < T - Ta:
            s[i] = V * (t - Ta / 2)
            s_dot[i] = V

        # Deceleration
        else:
            remaining = T - t
            s[i] = 1 - 0.5 * A * remaining**2
            s_dot[i] = A * remaining

    return times, s, s_dot


def linear_trajectory(p_start, p_end, duration, rate=100):
    # Return ramped positions and velocities along a straight line from p_start to p_end.
    p_start = np.asarray(p_start, dtype=float)
    p_end = np.asarray(p_end, dtype=float)

    times, s, s_dot = trapezoidal_profile(duration, rate)

    displacement = p_end - p_start

    positions = p_start + s[:, None] * displacement
    velocities = s_dot[:, None] * displacement

    return times, positions, velocities


def project_to_plane(p, n, d):
    # Return the closest point to p on the plane n @ x = d.
    p = np.asarray(p, dtype=float)
    n = np.asarray(n, dtype=float)

    return p - (np.dot(n, p) - d) * n


def line_points_on_plane(center, n, d, direction, length=0.32):
    # Return the two ends of a line of the given length on the plane, centered at center.
    n = np.asarray(n, dtype=float)
    direction = np.asarray(direction, dtype=float)

    center = project_to_plane(center, n, d)

    # Remove the component perpendicular to the plane
    direction = direction - np.dot(direction, n) * n

    norm = np.linalg.norm(direction)

    if norm < 1e-8:
        raise ValueError("Invalid line direction")

    direction = direction / norm

    p_start = center - (length / 2) * direction
    p_end = center + (length / 2) * direction

    return p_start, p_end