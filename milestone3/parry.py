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
from milestone3.trajectory import linear_trajectory
from milestone3.trajectory_executor import execute_trajectory
from milestone3.section_10_1 import plot_commands


BLADE_RADIUS = 0.015
CONTACT_FROM_TIP = 0.08
CONTACT_FRACTION = 0.4
STANDOFF = 0.06
PRESS = 0.020
MAX_MOVE = 0.025
MAX_TURN = np.radians(10.0)
NUDGE = 0.005
MAX_NUDGES = 6
DEBUG = True


def debug(message):
    # Print a debug message when DEBUG is on.
    if DEBUG:
        print(f"[parry debug] {message}")


def fmt(v):
    # Round an array to 3 decimals for printing.
    return np.round(np.asarray(v, dtype=float), 3).tolist()


def measure_saber(detector, color, duration=1.0, rate=30, max_spread=0.025):
    # Measure a saber's two ends for about a second and return their median, refusing if it moved.
    samples = []
    tries = 0
    t_end = time.time() + duration
    while time.time() < t_end:
        tries += 1
        ends = detector.query(color)
        if ends is not None:
            samples.append(np.asarray(ends, dtype=float))
        time.sleep(1.0 / rate)
    debug(f"measure {color}: saw it in {len(samples)} of {tries} tries")
    if len(samples) < 5:
        detection = detector.detection(color) if hasattr(detector, "detection") else None
        if detection is not None:
            debug(f"camera's last answer for {color}: ok={detection.ok}, reason={detection.reason!r}")
        raise RuntimeError(f"Saw the {color} saber in only {len(samples)} frames")
    ref = samples[0]
    aligned = np.array([
        s if np.linalg.norm(s[0] - ref[0]) <= np.linalg.norm(s[1] - ref[0]) else s[::-1]
        for s in samples
    ])
    ends = np.median(aligned, axis=0)
    spread = np.percentile(np.linalg.norm(aligned - ends, axis=2), 90)
    debug(f"measure {color}: ends {fmt(ends)}, length {np.linalg.norm(ends[1] - ends[0]):.3f} m, wobble {spread * 1000:.1f} mm")
    if spread > max_spread:
        raise RuntimeError(f"The {color} saber moved {spread * 1000:.0f} mm while measuring; hold it still")
    return ends


def plan_parry(T_tip_now, ends):
    # Plan the ready and contact tip poses that bring our blade straight onto theirs without rotating it.
    tip, hilt = ends
    u = (hilt - tip) / np.linalg.norm(hilt - tip)
    m = tip + CONTACT_FRACTION * (hilt - tip)
    v = T_tip_now[:3, 2]
    c_now = T_tip_now[:3, 3] - CONTACT_FROM_TIP * v
    w = np.cross(u, v)
    if np.linalg.norm(w) < 0.2:
        debug("blades nearly parallel; approaching straight across instead of along the cross product")
        w = (c_now - m) - ((c_now - m) @ u) * u
    w = w / np.linalg.norm(w)
    if (c_now - m) @ w < 0:
        w = -w
    gap = 2.0 * BLADE_RADIUS - PRESS
    T_contact = T_tip_now.copy()
    T_contact[:3, 3] = m + gap * w + CONTACT_FROM_TIP * v
    T_ready = T_contact.copy()
    T_ready[:3, 3] = T_contact[:3, 3] + STANDOFF * w
    debug(f"plan: their contact point {fmt(m)}, our blade dir {fmt(v)}, approach dir {fmt(-w)}")
    debug(f"plan: blades cross at {np.degrees(np.arccos(min(1.0, abs(u @ v)))):.0f} deg, "
          f"aiming centerlines {gap * 1000:.0f} mm apart (press {PRESS * 1000:.0f} mm)")
    debug(f"plan: ready tip {fmt(T_ready[:3, 3])}, contact tip {fmt(T_contact[:3, 3])}")
    return T_ready, T_contact, w


def line_change(ends_before, ends_after):
    # Return how far the TA blade's line shifted and how much it turned between two measurements.
    tip, hilt = ends_before
    u = (hilt - tip) / np.linalg.norm(hilt - tip)
    m = tip + CONTACT_FRACTION * (hilt - tip)
    a, b = ends_after
    u2 = (b - a) / np.linalg.norm(b - a)
    off = m - a
    shift = np.linalg.norm(off - (off @ u2) * u2)
    turn = np.arccos(min(1.0, abs(u @ u2)))
    return shift, turn


def surface_gap(T_tip, ends):
    # Return the gap between the two blade surfaces at our contact point (negative means pressing).
    tip, hilt = ends
    u = (hilt - tip) / np.linalg.norm(hilt - tip)
    c = T_tip[:3, 3] - CONTACT_FROM_TIP * T_tip[:3, 2]
    off = c - tip
    return np.linalg.norm(off - (off @ u) * u) - 2.0 * BLADE_RADIUS


def slide_to(robot, T_ee_tip, target, duration, allow_real=False, plot_direction=None):
    # Slide the saber tip in a straight line to a target point without rotating it.
    T_now = forward_kinematics(robot.joint_values) @ T_ee_tip
    debug(f"slide: from {fmt(T_now[:3, 3])} to {fmt(target)} "
          f"({np.linalg.norm(target - T_now[:3, 3]) * 1000:.0f} mm in {duration:.1f} s)")
    times, positions, velocities = linear_trajectory(T_now[:3, 3], target, duration)
    poses = np.repeat(T_now[None], len(times), axis=0)
    poses[:, :3, 3] = positions
    if plot_direction is not None:
        plot_commands(times, (positions - T_now[:3, 3]) @ plot_direction, velocities @ plot_direction)
    result = execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)
    settle(robot, T_ee_tip, target)
    return result


def settle(robot, T_ee_tip, target, timeout=1.5, tolerance=0.002):
    # Wait briefly for the arm to reach the target, and report if it stops short.
    t_end = time.time() + timeout
    while time.time() < t_end:
        tip = (forward_kinematics(robot.joint_values) @ T_ee_tip)[:3, 3]
        if np.linalg.norm(tip - target) < tolerance:
            debug(f"settle: arrived within {np.linalg.norm(tip - target) * 1000:.1f} mm of target")
            return
        time.sleep(0.05)
    tip = (forward_kinematics(robot.joint_values) @ T_ee_tip)[:3, 3]
    print(f"Arm settled {np.linalg.norm(tip - target) * 1000:.1f} mm from its target")


def parry(robot, detector, T_ee_tip, ta_color, duration=2.0, speed=0.08, allow_real=False):
    # Measure the TA saber, slide to a ready point, re-measure, then slide in until the blades touch.
    debug("step 1: measuring the TA saber before moving")
    ends = measure_saber(detector, ta_color)
    T_tip_now = forward_kinematics(robot.joint_values) @ T_ee_tip
    debug(f"our tip now {fmt(T_tip_now[:3, 3])}, "
          f"starting gap {surface_gap(T_tip_now, ends) * 1000:.0f} mm")
    T_ready, T_contact, w = plan_parry(T_tip_now, ends)
    print(f"\n10.3 - Parry: TA saber ends {np.round(ends, 3).tolist()}")
    distance = np.linalg.norm(T_ready[:3, 3] - T_tip_now[:3, 3])
    print(f"Sliding straight to the ready point: {distance:.3f} m, no rotation")
    debug("step 2: sliding to the ready point")
    slide_to(robot, T_ee_tip, T_ready[:3, 3], max(3.0, distance / speed), allow_real=allow_real)
    T_tip_ready = forward_kinematics(robot.joint_values) @ T_ee_tip
    debug(f"at ready point; gap to the first measurement {surface_gap(T_tip_ready, ends) * 1000:.0f} mm "
          f"(expect about {(STANDOFF - PRESS) * 1000:.0f} mm)")
    debug("step 3: re-measuring the TA saber")
    try:
        ends_again = measure_saber(detector, ta_color)
    except RuntimeError as error:
        print(f"Could not re-measure the TA saber ({error}); using the first measurement")
        ends_again = ends
    shift, turn = line_change(ends, ends_again)
    print(f"Re-measured TA saber: {np.round(ends_again, 3).tolist()} "
          f"(length {np.linalg.norm(ends_again[1] - ends_again[0]):.3f} m, was {np.linalg.norm(ends[1] - ends[0]):.3f} m)")
    print(f"Blade line shifted {shift * 1000:.0f} mm and turned {np.degrees(turn):.1f} deg since planning")
    if shift > MAX_MOVE or turn > MAX_TURN:
        raise RuntimeError("TA saber moved since planning; rerun the parry")
    debug("step 4: final approach to contact")
    _, T_contact, w = plan_parry(T_tip_ready, ends_again)
    result = slide_to(robot, T_ee_tip, T_contact[:3, 3], duration, allow_real=allow_real, plot_direction=-w)
    gap = surface_gap(forward_kinematics(robot.joint_values) @ T_ee_tip, ends_again)
    print(f"Predicted surface gap: {gap * 1000:.1f} mm (negative means a slight press)")
    for k in range(MAX_NUDGES):
        if input("Are the blades touching? [Y/n] ").strip().lower() != "n":
            debug(f"done after {k} nudge(s)")
            break
        tip = (forward_kinematics(robot.joint_values) @ T_ee_tip)[:3, 3]
        result = slide_to(robot, T_ee_tip, tip - NUDGE * w, 0.5, allow_real=allow_real)
        gap = surface_gap(forward_kinematics(robot.joint_values) @ T_ee_tip, ends_again)
        print(f"Nudged {NUDGE * 1000:.0f} mm closer; predicted surface gap now {gap * 1000:.1f} mm")
    else:
        debug(f"used all {MAX_NUDGES} nudges; camera or calibration may be off by more than "
              f"{(MAX_NUDGES * NUDGE + PRESS) * 1000:.0f} mm")
    return result