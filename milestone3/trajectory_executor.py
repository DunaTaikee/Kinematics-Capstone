import time
import numpy as np

from milestone1.kinematics import forward_kinematics
from milestone2.inverse_kinematics import inverse_kinematics, pose_error
from xarm7_lib.xarm7_mujoco import SimulatedXArm7


def tip_to_ee_pose(T_base_tip, T_ee_tip):
    """
    Convert a desired saber tip pose into a gripper pose.
    """
    return T_base_tip @ np.linalg.inv(T_ee_tip)


def solve_trajectory(tip_poses, T_ee_tip, q_init, limits=None):
    """
    Solve IK at each pose using the previous solution
    as the initial configuration.
    """
    q = np.asarray(q_init, dtype=float).copy()
    joint_trajectory = []

    for i, T_base_tip in enumerate(tip_poses):

        T_target = tip_to_ee_pose(T_base_tip, T_ee_tip)

        q, success, _ = inverse_kinematics(
            T_target,
            q,
            limits=limits,
        )

        if not success:
            raise RuntimeError(
                f"IK failed at trajectory point {i}"
            )

        # Verify the IK solution using FK
        T_actual = forward_kinematics(q)
        error = pose_error(T_actual, T_target)

        if not np.all(np.isfinite(q)):
            raise RuntimeError(
                f"Invalid joint configuration at point {i}"
            )

        if np.linalg.norm(error[:3]) > 1e-3:
            raise RuntimeError(
                f"Position error at point {i}"
            )

        if np.linalg.norm(error[3:]) > 1e-2:
            raise RuntimeError(
                f"Rotation error at point {i}"
            )

        joint_trajectory.append(q.copy())

    return np.array(joint_trajectory)


def execute_trajectory(robot, times, tip_poses, T_ee_tip,
                       allow_real=False):

    is_sim = isinstance(robot.robot, SimulatedXArm7)

    if not is_sim and not allow_real:
        raise RuntimeError(
            "Real robot execution is not enabled"
        )

    times = np.asarray(times, dtype=float)

    if len(times) < 2 or len(times) != len(tip_poses):
        raise ValueError("Invalid trajectory length")

    if not np.all(np.isfinite(times)):
        raise ValueError("Invalid trajectory timestamps")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be increasing")

    times = times - times[0]

    q_init = np.asarray(
        robot.joint_values, dtype=float
    ).copy()

    limits = (
        robot.robot.position_limit
        + np.array([0.1, -0.1])
    )

    print("Solving trajectory IK...")

    joint_trajectory = solve_trajectory(
        tip_poses,
        T_ee_tip,
        q_init,
        limits=limits,
    )

    # Check all configurations before execution
    print("Checking trajectory safety...")

    for i, q in enumerate(joint_trajectory):

        if not np.all(np.isfinite(q)):
            raise RuntimeError(
                f"Invalid configuration at {i}"
            )

        if np.any(q < limits[:, 0]) or np.any(q > limits[:, 1]):
            raise RuntimeError(
                f"Joint limit violation at {i}"
            )

        violation = robot.check_safety(q)

        if violation is not None:
            raise RuntimeError(
                f"Unsafe configuration at {i}: {violation}"
            )

    # Calculate joint velocities using finite differences
    joint_velocities = np.gradient(
        joint_trajectory, times, axis=0
    )

    joint_velocities[0] = 0
    joint_velocities[-1] = 0

    # Check velocities between consecutive configurations
    segment_velocities = (
        np.diff(joint_trajectory, axis=0)
        / np.diff(times)[:, None]
    )

    max_speed = np.max(np.abs(segment_velocities))

    print("Maximum joint speed (rad/s):", max_speed)

    if max_speed > 1.0:
        raise RuntimeError(
            "Joint trajectory speed is too high"
        )

    if np.max(np.abs(joint_trajectory[0] - q_init)) > 0.005:
        raise RuntimeError(
            "Trajectory does not start at current pose"
        )

    print("Trajectory configuration checks PASSED")

    input(
        "Review the path and clearance. "
        "Press Enter to execute..."
    )

    # Make sure the robot has not moved since planning
    if np.max(np.abs(robot.joint_values - q_init)) > 0.005:
        raise RuntimeError(
            "Robot moved after trajectory planning"
        )

    actual_times = []
    actual_poses = []

    dt = np.min(np.diff(times))

    start_time = time.perf_counter()
    last_send = None

    try:

        for i, q in enumerate(joint_trajectory):

            # Follow the scheduled trajectory time
            deadline = start_time + times[i]

            if last_send is not None:

                if is_sim:
                    # Allow simulation to run slower if necessary
                    interval = times[i] - times[i - 1]

                    deadline = max(
                        deadline,
                        last_send + interval
                    )

                else:
                    # Preserve command spacing on real hardware
                    interval = times[i] - times[i - 1]

                    deadline = max(
                        deadline,
                        last_send + interval
                    )

            remaining = deadline - time.perf_counter()

            if remaining > 0:
                time.sleep(remaining)

            elapsed = time.perf_counter() - start_time

            # Keep the timing check for real hardware
            if not is_sim and elapsed - times[i] > 2 * dt:
                raise RuntimeError(
                    "Trajectory execution fell behind"
                )

            last_send = time.perf_counter()

            robot.servo_joints(
                q,
                velocities=joint_velocities[i],
            )

            q_actual = np.asarray(
                robot.joint_values, dtype=float
            )

            if not np.all(np.isfinite(q_actual)):
                raise RuntimeError(
                    "Invalid measured joint values"
                )

            if np.max(np.abs(q_actual - q)) > 0.1:
                raise RuntimeError(
                    "Excessive joint tracking error"
                )

            T_actual = (
                forward_kinematics(q_actual)
                @ T_ee_tip
            )

            actual_poses.append(T_actual)

            actual_times.append(
                time.perf_counter() - start_time
            )

        time.sleep(0.1)

    finally:
        robot.stop()

    print("Trajectory execution completed")
    print("Scheduled duration:", times[-1])
    print("Actual duration:", actual_times[-1])

    return np.array(actual_times), np.array(actual_poses)