# import time

# import numpy as np

# from milestone1.kinematics import forward_kinematics
# from milestone2.inverse_kinematics import inverse_kinematics
# from milestone2.demo_ik_poses import move_to_pose
# from milestone2.tip_transform import rotation_between, skew
# from milestone3.trajectory import linear_trajectory
# from milestone3.trajectory_executor import execute_trajectory
# from milestone3.section_10_1 import plot_commands


# BLADE_RADIUS = 0.015
# CONTACT_FROM_TIP = 0.08
# CONTACT_FRACTION = 0.4
# STANDOFF = 0.06
# PRESS = 0.002
# MAX_MOVE = 0.01


# def measure_saber(detector, color, duration=1.0, rate=30, max_spread=0.01):
#     samples = []
#     t_end = time.time() + duration
#     while time.time() < t_end:
#         ends = detector.query(color)
#         if ends is not None:
#             samples.append(np.asarray(ends, dtype=float))
#         time.sleep(1.0 / rate)
#     if len(samples) < 5:
#         raise RuntimeError(f"Saw the {color} saber in only {len(samples)} frames")
#     ref = samples[0]
#     aligned = np.array([
#         s if np.linalg.norm(s[0] - ref[0]) <= np.linalg.norm(s[1] - ref[0]) else s[::-1]
#         for s in samples
#     ])
#     ends = np.median(aligned, axis=0)
#     spread = np.percentile(np.linalg.norm(aligned - ends, axis=2), 90)
#     if spread > max_spread:
#         raise RuntimeError(f"The {color} saber moved {spread * 1000:.0f} mm while measuring; hold it still")
#     return ends


# def plan_parry(T_tip_now, ends):
#     tip, hilt = ends
#     u = (hilt - tip) / np.linalg.norm(hilt - tip)
#     m = tip + CONTACT_FRACTION * (hilt - tip)
#     w = T_tip_now[:3, 3] - m
#     w = w - (w @ u) * u
#     if np.linalg.norm(w) < 1e-6:
#         raise RuntimeError("Our tip is on the line of their blade; move the arm and retry")
#     w = w / np.linalg.norm(w)
#     v = np.cross(u, w)
#     if v @ T_tip_now[:3, 2] < 0:
#         v = -v
#     R = rotation_between(T_tip_now[:3, 2], v) @ T_tip_now[:3, :3]
#     gap = 2.0 * BLADE_RADIUS - PRESS
#     T_ready = np.eye(4)
#     T_ready[:3, :3] = R
#     T_ready[:3, 3] = m + (gap + STANDOFF) * w + CONTACT_FROM_TIP * v
#     T_contact = T_ready.copy()
#     T_contact[:3, 3] = m + gap * w + CONTACT_FROM_TIP * v
#     return T_ready, T_contact, w


# def reachable_roll(robot, T_ee_tip, T_ready, T_contact, limits):
#     q_now = np.asarray(robot.joint_values, dtype=float)
#     tip_to_ee = np.linalg.inv(T_ee_tip)
#     K = skew(T_ready[:3, 2])
#     best = None
#     for angle in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
#         R_roll = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K
#         A = T_ready.copy()
#         A[:3, :3] = R_roll @ T_ready[:3, :3]
#         B = T_contact.copy()
#         B[:3, :3] = A[:3, :3]
#         q_a, ok_a, _ = inverse_kinematics(A @ tip_to_ee, q_now, limits)
#         if not ok_a or robot.check_safety(q_a) is not None:
#             continue
#         q_b, ok_b, _ = inverse_kinematics(B @ tip_to_ee, q_a, limits)
#         if not ok_b or robot.check_safety(q_b) is not None:
#             continue
#         cost = np.linalg.norm(q_a - q_now)
#         if best is None or cost < best[0]:
#             best = (cost, A, B)
#     if best is None:
#         raise RuntimeError("Cannot reach a blocking pose for this saber; ask the TA to hold it closer")
#     return best[1], best[2]


# def surface_gap(T_tip, ends):
#     tip, hilt = ends
#     u = (hilt - tip) / np.linalg.norm(hilt - tip)
#     c = T_tip[:3, 3] - CONTACT_FROM_TIP * T_tip[:3, 2]
#     off = c - tip
#     return np.linalg.norm(off - (off @ u) * u) - 2.0 * BLADE_RADIUS


# def parry(robot, detector, T_ee_tip, ta_color, duration=2.0, allow_real=False):
#     limits = robot.robot.position_limit + np.array([0.1, -0.1])
#     ends = measure_saber(detector, ta_color)
#     T_tip_now = forward_kinematics(robot.joint_values) @ T_ee_tip
#     T_ready, T_contact, w = plan_parry(T_tip_now, ends)
#     T_ready, T_contact = reachable_roll(robot, T_ee_tip, T_ready, T_contact, limits)
#     print(f"\n10.3 - Parry: TA saber ends {np.round(ends, 3).tolist()}")
#     move_to_pose(robot, T_ready @ np.linalg.inv(T_ee_tip), limits, speed=0.2)
#     ends_again = measure_saber(detector, ta_color)
#     moved = min(
#         np.max(np.linalg.norm(ends_again - ends, axis=1)),
#         np.max(np.linalg.norm(ends_again[::-1] - ends, axis=1)),
#     )
#     if moved > MAX_MOVE:
#         raise RuntimeError(f"TA saber moved {moved * 1000:.0f} mm since planning; rerun the parry")
#     T_start = forward_kinematics(robot.joint_values) @ T_ee_tip
#     times, positions, velocities = linear_trajectory(T_start[:3, 3], T_contact[:3, 3], duration)
#     poses = np.repeat(T_start[None], len(times), axis=0)
#     poses[:, :3, 3] = positions
#     plot_commands(times, (positions - T_start[:3, 3]) @ -w, velocities @ -w)
#     result = execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)
#     gap = surface_gap(forward_kinematics(robot.joint_values) @ T_ee_tip, ends)
#     print(f"Predicted surface gap: {gap * 1000:.1f} mm (negative means a slight press)")
#     return result

import time

import numpy as np

from milestone1.kinematics import forward_kinematics
from milestone2.inverse_kinematics import inverse_kinematics
from milestone2.tip_transform import rotation_between, skew
from milestone3.trajectory import linear_trajectory, trapezoidal_profile
from milestone3.slerp_trajectory import matrix_to_quaternion, quaternion_to_matrix, quaternion_slerp
from milestone3.trajectory_executor import execute_trajectory
from milestone3.section_10_1 import plot_commands


BLADE_RADIUS = 0.015
CONTACT_FROM_TIP = 0.08
CONTACT_FRACTION = 0.4
STANDOFF = 0.06
PRESS = 0.002
MAX_MOVE = 0.025


def measure_saber(detector, color, duration=1.0, rate=30, max_spread=0.025):
    samples = []
    t_end = time.time() + duration
    while time.time() < t_end:
        ends = detector.query(color)
        if ends is not None:
            samples.append(np.asarray(ends, dtype=float))
        time.sleep(1.0 / rate)
    if len(samples) < 5:
        raise RuntimeError(f"Saw the {color} saber in only {len(samples)} frames")
    ref = samples[0]
    aligned = np.array([
        s if np.linalg.norm(s[0] - ref[0]) <= np.linalg.norm(s[1] - ref[0]) else s[::-1]
        for s in samples
    ])
    ends = np.median(aligned, axis=0)
    spread = np.percentile(np.linalg.norm(aligned - ends, axis=2), 90)
    if spread > max_spread:
        raise RuntimeError(f"The {color} saber moved {spread * 1000:.0f} mm while measuring; hold it still")
    return ends


def plan_parry(T_tip_now, ends):
    tip, hilt = ends
    u = (hilt - tip) / np.linalg.norm(hilt - tip)
    m = tip + CONTACT_FRACTION * (hilt - tip)
    w = T_tip_now[:3, 3] - m
    w = w - (w @ u) * u
    if np.linalg.norm(w) < 1e-6:
        raise RuntimeError("Our tip is on the line of their blade; move the arm and retry")
    w = w / np.linalg.norm(w)
    v = np.cross(u, w)
    if v @ T_tip_now[:3, 2] < 0:
        v = -v
    R = rotation_between(T_tip_now[:3, 2], v) @ T_tip_now[:3, :3]
    gap = 2.0 * BLADE_RADIUS - PRESS
    T_ready = np.eye(4)
    T_ready[:3, :3] = R
    T_ready[:3, 3] = m + (gap + STANDOFF) * w + CONTACT_FROM_TIP * v
    T_contact = T_ready.copy()
    T_contact[:3, 3] = m + gap * w + CONTACT_FROM_TIP * v
    return T_ready, T_contact, w


def reachable_roll(robot, T_ee_tip, T_ready, T_contact, limits):
    q_now = np.asarray(robot.joint_values, dtype=float)
    tip_to_ee = np.linalg.inv(T_ee_tip)
    K = skew(T_ready[:3, 2])
    best = None
    for angle in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        R_roll = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K
        A = T_ready.copy()
        A[:3, :3] = R_roll @ T_ready[:3, :3]
        B = T_contact.copy()
        B[:3, :3] = A[:3, :3]
        q_a, ok_a, _ = inverse_kinematics(A @ tip_to_ee, q_now, limits)
        if not ok_a or robot.check_safety(q_a) is not None:
            continue
        q_b, ok_b, _ = inverse_kinematics(B @ tip_to_ee, q_a, limits)
        if not ok_b or robot.check_safety(q_b) is not None:
            continue
        cost = np.linalg.norm(q_a - q_now)
        if best is None or cost < best[0]:
            best = (cost, A, B)
    if best is None:
        raise RuntimeError("Cannot reach a blocking pose for this saber; ask the TA to hold it closer")
    return best[1], best[2]


def surface_gap(T_tip, ends):
    tip, hilt = ends
    u = (hilt - tip) / np.linalg.norm(hilt - tip)
    c = T_tip[:3, 3] - CONTACT_FROM_TIP * T_tip[:3, 2]
    off = c - tip
    return np.linalg.norm(off - (off @ u) * u) - 2.0 * BLADE_RADIUS


def turn_in_place(robot, T_ee_tip, R_tip_goal, turn_speed=0.5, allow_real=False):
    T_ee_now = forward_kinematics(robot.joint_values)
    R_ee_goal = R_tip_goal @ T_ee_tip[:3, :3].T
    q0 = matrix_to_quaternion(T_ee_now[:3, :3])
    q1 = matrix_to_quaternion(R_ee_goal)
    angle = 2.0 * np.arccos(min(1.0, abs(q0 @ q1)))
    duration = max(2.0, angle / turn_speed)
    times, s, _ = trapezoidal_profile(duration, 100)
    poses = []
    for si in s:
        T_ee = T_ee_now.copy()
        T_ee[:3, :3] = quaternion_to_matrix(quaternion_slerp(q0, q1, si))
        poses.append(T_ee @ T_ee_tip)
    print(f"Turning the blade {np.degrees(angle):.0f} deg at the wrist in {duration:.1f} s")
    return execute_trajectory(robot, times, np.array(poses), T_ee_tip, allow_real=allow_real)


def straight_move(robot, T_ee_tip, T_goal, speed=0.08, allow_real=False):
    turn_in_place(robot, T_ee_tip, T_goal[:3, :3], allow_real=allow_real)
    T_now = forward_kinematics(robot.joint_values) @ T_ee_tip
    distance = np.linalg.norm(T_goal[:3, 3] - T_now[:3, 3])
    duration = max(3.0, distance / speed)
    times, positions, _ = linear_trajectory(T_now[:3, 3], T_goal[:3, 3], duration)
    poses = np.repeat(T_now[None], len(times), axis=0)
    poses[:, :3, 3] = positions
    print(f"Straight move to the ready pose: {distance:.3f} m in {duration:.1f} s")
    return execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)


def parry(robot, detector, T_ee_tip, ta_color, duration=2.0, allow_real=False):
    limits = robot.robot.position_limit + np.array([0.1, -0.1])
    ends = measure_saber(detector, ta_color)
    T_tip_now = forward_kinematics(robot.joint_values) @ T_ee_tip
    T_ready, T_contact, w = plan_parry(T_tip_now, ends)
    T_ready, T_contact = reachable_roll(robot, T_ee_tip, T_ready, T_contact, limits)
    print(f"\n10.3 - Parry: TA saber ends {np.round(ends, 3).tolist()}")
    straight_move(robot, T_ee_tip, T_ready, allow_real=allow_real)
    ends_again = measure_saber(detector, ta_color)
    moved = min(
        np.max(np.linalg.norm(ends_again - ends, axis=1)),
        np.max(np.linalg.norm(ends_again[::-1] - ends, axis=1)),
    )
    if moved > MAX_MOVE:
        raise RuntimeError(f"TA saber moved {moved * 1000:.0f} mm since planning; rerun the parry")
    T_start = forward_kinematics(robot.joint_values) @ T_ee_tip
    times, positions, velocities = linear_trajectory(T_start[:3, 3], T_contact[:3, 3], duration)
    poses = np.repeat(T_start[None], len(times), axis=0)
    poses[:, :3, 3] = positions
    plot_commands(times, (positions - T_start[:3, 3]) @ -w, velocities @ -w)
    result = execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)
    gap = surface_gap(forward_kinematics(robot.joint_values) @ T_ee_tip, ends)
    print(f"Predicted surface gap: {gap * 1000:.1f} mm (negative means a slight press)")
    return result