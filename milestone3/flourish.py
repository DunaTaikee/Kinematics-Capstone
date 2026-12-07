import numpy as np

from milestone1.kinematics import forward_kinematics
from milestone2.tip_transform import skew
from milestone3.trajectory import trapezoidal_profile
from milestone3.slerp_trajectory import matrix_to_quaternion, quaternion_to_matrix, quaternion_slerp
from milestone3.trajectory_executor import execute_trajectory
from milestone3.trajectory_executor import execute_trajectory, solve_trajectory

RADIUS = 0.04
CIRCLE_AXES = ([0.0, 1.0, 0.0], [0.0, 0.0, 1.0])
TILT_AXIS = [1.0, 0.0, 0.0]
TILT_DEGREES = 20.0

KEYFRAMES = [
    ([0.0, 0.0, 0.08], [0.0, 0.0, 1.0], 30),
    ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0),
]


def rotation(axis, degrees):
    # Return the rotation matrix for turning a number of degrees about an axis (Rodrigues' formula).
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = skew(a)
    th = np.radians(degrees)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * K @ K


def circle_poses(T_start, theta):
    # Return tip poses around a circle through the start point, with the blade gently tilting back and forth.
    e1 = np.asarray(CIRCLE_AXES[0], dtype=float)
    e2 = np.asarray(CIRCLE_AXES[1], dtype=float)
    center = T_start[:3, 3] - RADIUS * e1
    poses = []
    for th in theta:
        T = np.eye(4)
        T[:3, :3] = rotation(TILT_AXIS, TILT_DEGREES * np.sin(th)) @ T_start[:3, :3]
        T[:3, 3] = center + RADIUS * (np.cos(th) * e1 + np.sin(th) * e2)
        poses.append(T)
    return np.array(poses)


def plan_circle(T_start, duration, rate=100):
    # Plan one ramped lap of the circle over the given duration.
    times, s, _ = trapezoidal_profile(duration, rate)
    return times, circle_poses(T_start, 2.0 * np.pi * s)


def keyframe_poses(T_start):
    # Return the start pose followed by each KEYFRAMES pose, offset and rotated from the start.
    poses = [T_start]
    for offset, axis, angle in KEYFRAMES:
        T = np.eye(4)
        T[:3, :3] = rotation(axis, angle) @ T_start[:3, :3]
        T[:3, 3] = T_start[:3, 3] + np.asarray(offset, dtype=float)
        poses.append(T)
    return poses


def plan_keyframes(T_start, segment_time, rate=100):
    # Plan ramped moves between the keyframe poses, with linear position and slerp orientation.
    keys = keyframe_poses(T_start)
    all_times = []
    all_poses = []
    t_offset = 0.0
    for A, B in zip(keys[:-1], keys[1:]):
        times, s, _ = trapezoidal_profile(segment_time, rate)
        qa = matrix_to_quaternion(A[:3, :3])
        qb = matrix_to_quaternion(B[:3, :3])
        for i in range(len(times)):
            if all_poses and i == 0:
                continue
            T = np.eye(4)
            T[:3, :3] = quaternion_to_matrix(quaternion_slerp(qa, qb, s[i]))
            T[:3, 3] = (1.0 - s[i]) * A[:3, 3] + s[i] * B[:3, 3]
            all_times.append(t_offset + times[i])
            all_poses.append(T)
        t_offset += times[-1]
    return np.array(all_times), np.array(all_poses)


def plan_flourish(T_start, circle_duration, rise_duration, rate=100):
    # Join the circle and the rise-and-turn moves into one trajectory that starts and ends at T_start.
    t_circle, p_circle = plan_circle(T_start, circle_duration, rate)
    t_rise, p_rise = plan_keyframes(T_start, rise_duration / len(KEYFRAMES), rate)
    times = np.concatenate([t_circle, t_circle[-1] + t_rise[1:]])
    poses = np.concatenate([p_circle, p_rise[1:]])
    return times, poses


def check_speeds(robot, T_ee_tip, times, poses, circle_duration):
    # Solve IK for the planned flourish and report the fastest joint speed, which joint, and when.
    q_now = np.asarray(robot.joint_values, dtype=float)
    limits = robot.robot.position_limit + np.array([0.1, -0.1])
    joints = solve_trajectory(poses, T_ee_tip, q_now, limits)
    steps = np.abs(np.diff(joints, axis=0))
    speeds = steps / np.diff(times)[:, None]
    i, j = np.unravel_index(np.argmax(speeds), speeds.shape)
    part = "circle" if times[i] < circle_duration else "rise-and-turn"
    print(f"[flourish check] peak joint speed {speeds[i, j]:.2f} rad/s on joint {j + 1} "
          f"at t = {times[i]:.2f} s (during the {part}); biggest single step {steps[i, j]:.3f} rad")
    return speeds[i, j], steps[i, j], j + 1, part


def flourish(robot, T_ee_tip, duration=6.0, circle_duration=8.0, q_start=None, allow_real=False):
    # Run the flourish from the current or start pose, slowing it down if the joints would move too fast.
    if q_start is not None:
        input("TA: move your saber away. Stand clear, then press Enter to return to the start pose...")
        robot.set_joint_targets(np.asarray(q_start, dtype=float), speed=0.3, wait=True)
    T_start = forward_kinematics(robot.joint_values) @ T_ee_tip
    for _ in range(3):
        times, poses = plan_flourish(T_start, circle_duration, duration)
        peak, step, joint, part = check_speeds(robot, T_ee_tip, times, poses, circle_duration)
        if peak <= 0.8:
            break
        if step > 0.15:
            raise RuntimeError(
                f"joint {joint} jumps {step:.2f} rad in one step during the {part}: the arm flips posture there, "
                f"so slowing down won't help. Try TILT_DEGREES = 0, a different CIRCLE_AXES, or a different start pose")
        scale = peak / 0.8
        circle_duration *= scale
        duration *= scale
        print(f"[flourish check] too fast; slowing down to circle {circle_duration:.1f} s, rise {duration:.1f} s")
    print(f"\n10.4 - Flourish: circle (radius {RADIUS * 100:.0f} cm, gentle {TILT_DEGREES:.0f} deg tilt), "
          f"then rise 8 cm while turning 30 deg ({times[-1]:.0f} s total)")
    return execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)