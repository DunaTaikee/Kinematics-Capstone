import numpy as np
import matplotlib.pyplot as plt

from milestone1.kinematics import forward_kinematics
from milestone2.tip_transform import rotation_between

from milestone3.trajectory import (
    linear_trajectory,
    project_to_plane,
)

from milestone3.slerp_trajectory import slerp_trajectory
from milestone3.trajectory_executor import execute_trajectory, solve_trajectory


def plan_linear(T_start, n, d, direction,
                length=0.32, duration=6.0, rate=100):

    # Plan a ramped straight line on the plane, out along the direction and back, keeping the blade's orientation.
    n = np.asarray(n, dtype=float)
    direction = np.asarray(direction, dtype=float)

    # Project the starting tip onto the calibrated plane
    p_start = project_to_plane(T_start[:3, 3], n, d)
    R_start = T_start[:3, :3]

    # Make the direction parallel to the plane
    direction = direction - (direction @ n) * n

    if np.linalg.norm(direction) < 1e-8:
        raise ValueError("Invalid line direction")

    direction = direction / np.linalg.norm(direction)

    p_end = p_start + length * direction

    # Forward motion
    times, positions, velocities = linear_trajectory(
        p_start,
        p_end,
        duration,
        rate,
    )

    # Backward motion
    t_back, p_back, v_back = linear_trajectory(
        p_end,
        p_start,
        duration,
        rate,
    )

    # Combine both motions
    times = np.concatenate([
        times,
        times[-1] + t_back[1:],
    ])

    positions = np.vstack([
        positions,
        p_back[1:],
    ])

    velocities = np.vstack([
        velocities,
        v_back[1:],
    ])

    # Construct desired tip poses
    poses = []

    for p in positions:
        T = np.eye(4)
        T[:3, :3] = R_start
        T[:3, 3] = p

        poses.append(T)

    # Signed displacement and velocity along the line
    displacement = (positions - p_start) @ direction
    speed = velocities @ direction

    return times, np.array(poses), displacement, speed


def plan_slerp(T_start, n, d,
               azimuth_change=60,
               polar_change=50,
               duration=6.0, rate=100):

    # Plan a slerp arc that keeps the tip fixed on the plane while the blade swings by the given angles.
    n = np.asarray(n, dtype=float)

    position = project_to_plane(
        T_start[:3, 3], n, d
    )

    R_start = T_start[:3, :3]
    z_start = R_start[:, 2]

    # Starting polar angle
    theta_start = np.arccos(
        np.clip(z_start @ n, -1.0, 1.0)
    )

    # Construct coordinate system on the plane
    u = z_start - (z_start @ n) * n

    if np.linalg.norm(u) < 1e-6:
        raise ValueError("Starting azimuth is undefined")

    u = u / np.linalg.norm(u)
    v = np.cross(n, u)

    # Desired spherical angles
    phi_end = np.radians(azimuth_change)

    theta_end = (
        theta_start + np.radians(polar_change)
    )

    if not 0 < theta_end < np.pi:
        raise ValueError("Choose a different polar change")

    # Desired saber direction
    z_end = (
        np.sin(theta_end) * np.cos(phi_end) * u
        + np.sin(theta_end) * np.sin(phi_end) * v
        + np.cos(theta_end) * n
    )

    # Convert direction into rotation
    R_change = rotation_between(z_start, z_end)
    R_end = R_change @ R_start

    return slerp_trajectory(
        position,
        R_start,
        R_end,
        duration,
        rate,
    )


def plot_commands(times, positions, velocities,
                  angular=False):

    # Plot the commanded position and velocity against time.
    if angular:

        positions = np.degrees(positions)
        velocities = np.degrees(velocities)

        pos_label = "Angular position (degrees)"
        vel_label = "Angular velocity (degrees/s)"

    else:

        pos_label = "Displacement (m)"
        vel_label = "Velocity (m/s)"

    fig, axes = plt.subplots(2, 1, figsize=(8, 6))

    axes[0].plot(times, positions)
    axes[0].set_ylabel(pos_label)
    axes[0].set_title("Commanded Position")
    axes[0].grid(True)

    axes[1].plot(times, velocities)
    axes[1].set_ylabel(vel_label)
    axes[1].set_xlabel("Time (s)")
    axes[1].set_title("Commanded Velocity")
    axes[1].grid(True)

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.01)

    return fig


def run_plan(robot, T_ee_tip, T_start,
             times, poses, positions, velocities,
             angular=False, rate=100,
             allow_real=False):

    # Determine the distance from the current tip
    # to the planned starting point
    # Add an approach onto the plane if needed, plot the commands, and execute the trajectory.
    p_current = T_start[:3, 3]
    p_target = poses[0, :3, 3]

    distance = np.linalg.norm(p_target - p_current)

    if distance > 0.10:
        raise RuntimeError(
            "Tip is too far from the plane. "
            "Choose a closer validated starting pose."
        )

    approach_duration = 0.0

    # Approach the plane if necessary
    if distance > 1e-6:

        approach_duration = 6.0

        t_approach, p_approach, _ = linear_trajectory(
            p_current,
            p_target,
            duration=approach_duration,
            rate=rate,
        )

        approach_poses = np.repeat(
            T_start[None, :, :],
            len(t_approach),
            axis=0,
        )

        approach_poses[:, :3, 3] = p_approach

        all_times = np.concatenate([
            t_approach[:-1],
            approach_duration + times,
        ])

        all_poses = np.concatenate([
            approach_poses[:-1],
            poses,
        ])

    else:

        all_times = times
        all_poses = poses

    # Display commanded motion
    plot_commands(
        times + approach_duration,
        positions,
        velocities,
        angular=angular,
    )

    return execute_trajectory(
        robot,
        all_times,
        all_poses,
        T_ee_tip,
        allow_real=allow_real,
    )


def run_linear(robot, T_ee_tip, n, d,
               direction=(0, 1, 0),
               length=0.32,
               duration=6.0,
               rate=100,
               allow_real=False):

    # Plan and run the linear motion (10.1.1) from the current tip pose.
    T_start = (
        forward_kinematics(robot.joint_values)
        @ T_ee_tip
    )

    times, poses, positions, velocities = plan_linear(
        T_start,
        n,
        d,
        direction,
        length,
        duration,
        rate,
    )

    print("\n10.1.1 - Linear motion")

    return run_plan(
        robot,
        T_ee_tip,
        T_start,
        times,
        poses,
        positions,
        velocities,
        angular=False,
        rate=rate,
        allow_real=allow_real,
    )

def plan_reachable_slerp(robot, T_ee_tip, T_start, n, d,
                         azimuth_change=60, polar_change=50,
                         duration=6.0, rate=100):
    # Try the four slerp swing directions and return the first that is reachable and stays in the safety box.
    q_now = np.asarray(robot.joint_values, dtype=float)
    limits = robot.robot.position_limit + np.array([0.1, -0.1])
    for az_sign in (1, -1):
        for po_sign in (1, -1):
            try:
                plan = plan_slerp(T_start, n, d, az_sign * azimuth_change,
                                  po_sign * polar_change, duration, rate)
                joints = solve_trajectory(plan[1][::10], T_ee_tip, q_now, limits)
            except (RuntimeError, ValueError):
                continue
            if any(robot.check_safety(q) is not None for q in joints):
                print(f"Skipping azimuth {az_sign * azimuth_change:+d}, polar {po_sign * polar_change:+d}: leaves the safety box")
                continue
            print(f"Using azimuth {az_sign * azimuth_change:+d}, polar {po_sign * polar_change:+d}")
            return plan
    raise RuntimeError("No safe slerp arc from this pose; sweep the plane further in front of the robot")

def run_slerp(robot, T_ee_tip, n, d,
              azimuth_change=60,
              polar_change=50,
              duration=6.0,
              rate=100,
              allow_real=False):

    # Plan and run the slerp motion (10.1.2) from the current tip pose.
    T_start = (
        forward_kinematics(robot.joint_values)
        @ T_ee_tip
    )

    times, poses, angles, velocities = plan_reachable_slerp(
        robot, T_ee_tip, T_start, n, d,
        azimuth_change, polar_change, duration, rate,
    )

    print("\n10.1.2 - SLERP motion")

    return run_plan(
        robot,
        T_ee_tip,
        T_start,
        times,
        poses,
        angles,
        velocities,
        angular=True,
        rate=rate,
        allow_real=allow_real,
    )