import time

import numpy as np
import matplotlib.pyplot as plt

from milestone1.kinematics import forward_kinematics
from milestone2.inverse_kinematics import inverse_kinematics, pose_error
from milestone2.demo_ik_poses import move_to_pose
from milestone2.tip_transform import skew
from milestone3.trajectory import trapezoidal_profile
from milestone3.trajectory_executor import execute_trajectory
from milestone3.section_10_1 import plot_commands


BLADE_LENGTH = 0.255
CENTER = np.array([0.45, 0.0, 0.35])
RADIUS = 0.08
AXES = ([0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
DEBUG = True


def debug(message):
    if DEBUG:
        print(f"[flourish debug] {message}")


def fmt(v):
    return np.round(np.asarray(v, dtype=float), 3).tolist()


def circle_basis(axis):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    helper = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(a, helper)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    return a, e1, e2


def mobius_poses(axis, theta, roll):
    a, e1, e2 = circle_basis(axis)
    c, s = np.cos(roll), np.sin(roll)
    R_roll = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    poses = []
    for th in theta:
        r = np.cos(th) * e1 + np.sin(th) * e2
        t = -np.sin(th) * e1 + np.cos(th) * e2
        b = np.cos(th / 2) * r + np.sin(th / 2) * a
        T = np.eye(4)
        T[:3, :3] = np.column_stack([t, np.cross(b, t), b]) @ R_roll
        T[:3, 3] = CENTER + RADIUS * r + 0.5 * BLADE_LENGTH * b
        poses.append(T)
    return np.array(poses)


def largest_joint_jump(robot, poses, tip_to_ee, q_start, limits):
    q = q_start
    worst = 0.0
    for i, T in enumerate(poses):
        q_next, ok, _ = inverse_kinematics(T @ tip_to_ee, q, limits, max_iters=500)
        if not ok:
            return None, f"IK failed at check point {i + 1}"
        violation = robot.check_safety(q_next)
        if violation is not None:
            return None, f"unsafe at check point {i + 1}: {violation}"
        worst = max(worst, np.max(np.abs(q_next - q)))
        q = q_next
    return worst, "ok"


def plan_flourish(robot, T_ee_tip, limits, duration=20.0, rate=100, samples=36):
    q_now = np.asarray(robot.joint_values, dtype=float)
    tip_to_ee = np.linalg.inv(T_ee_tip)
    check = np.linspace(0.0, 2.0 * np.pi, samples)
    best = None
    tried = reachable = 0
    t0 = time.time()
    for axis in AXES:
        for roll in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
            tried += 1
            poses = mobius_poses(axis, check, roll)
            q_first, ok, _ = inverse_kinematics(poses[0] @ tip_to_ee, q_now, limits)
            if not ok or robot.check_safety(q_first) is not None:
                continue
            cost, why = largest_joint_jump(robot, poses[1:], tip_to_ee, q_first, limits)
            if cost is None:
                continue
            reachable += 1
            if best is None or cost < best[0]:
                best = (cost, axis, roll)
                debug(f"new best: axis {axis}, roll {np.degrees(roll):.0f} deg, largest joint step {cost:.3f} rad")
    debug(f"planning: {reachable} of {tried} options reachable and safe, took {time.time() - t0:.1f} s")
    if best is None:
        raise RuntimeError("No reachable Mobius strip; try a different CENTER or a smaller RADIUS")
    times, s, s_dot = trapezoidal_profile(duration, rate)
    theta = 2.0 * np.pi * s
    poses = mobius_poses(best[1], theta, best[2])
    return times, poses, theta, 2.0 * np.pi * s_dot, best[1]


def plot_mobius(poses, step=10):
    fig = plt.figure(figsize=(6, 6))
    ax = fig.add_subplot(projection="3d")
    for T in poses[::step]:
        tip = T[:3, 3]
        hilt = tip - BLADE_LENGTH * T[:3, 2]
        ax.plot([hilt[0], tip[0]], [hilt[1], tip[1]], [hilt[2], tip[2]], color="tab:green")
    ax.set_title("Planned blade sweep (Mobius strip)")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    plt.show(block=False)
    plt.pause(0.01)
    return fig


def move_to_center(robot, T_ee_tip, limits):
    q_now = np.asarray(robot.joint_values, dtype=float)
    T_tip = forward_kinematics(q_now) @ T_ee_tip
    debug(f"tip now {fmt(T_tip[:3, 3])}, blade dir {fmt(T_tip[:3, 2])}, joints {fmt(q_now)}")
    print(f"Moving the saber tip to the center {CENTER.tolist()}")
    tip_to_ee = np.linalg.inv(T_ee_tip)
    K = skew(T_tip[:3, 2])
    for angle in np.linspace(0.0, 2.0 * np.pi, 12, endpoint=False):
        R_roll = np.eye(3) + np.sin(angle) * K + (1.0 - np.cos(angle)) * K @ K
        T_goal = np.eye(4)
        T_goal[:3, :3] = R_roll @ T_tip[:3, :3]
        T_goal[:3, 3] = CENTER
        T_ee_goal = T_goal @ tip_to_ee
        q, ok, iters = inverse_kinematics(T_ee_goal, q_now, limits, max_iters=3000)
        e = pose_error(forward_kinematics(q), T_ee_goal)
        violation = robot.check_safety(q)
        debug(f"center with roll {np.degrees(angle):3.0f} deg: converged={ok}, "
              f"pos err {np.linalg.norm(e[:3]) * 1000:.1f} mm, rot err {np.linalg.norm(e[3:]):.4f} rad, "
              f"safe={violation is None}")
        if ok and np.linalg.norm(e[:3]) < 1e-3 and np.linalg.norm(e[3:]) < 1e-2 and violation is None:
            debug(f"using roll {np.degrees(angle):.0f} deg, joints {fmt(q)}")
            input("Stand clear. Press Enter to move to the center...")
            robot.set_joint_targets(q, speed=0.3, wait=True)
            return True
    print("Could not reach the center with this blade angle; planning the flourish from here")
    return False

def return_to_start(robot, q_start):
    q_now = np.asarray(robot.joint_values, dtype=float)
    q_start = np.asarray(q_start, dtype=float)
    debug(f"joints now {fmt(q_now)}")
    debug(f"start pose {fmt(q_start)}, biggest joint change {np.max(np.abs(q_start - q_now)):.2f} rad")
    violation = robot.check_safety(q_start)
    if violation is not None:
        raise RuntimeError(f"Start pose is not safe: {violation}")
    input("TA: move your saber away. Stand clear, then press Enter to return to the start pose...")
    robot.set_joint_targets(q_start, speed=0.3, wait=True)

def flourish(robot, T_ee_tip, duration=20.0, q_start=None, allow_real=False):
    limits = robot.robot.position_limit + np.array([0.1, -0.1])
    if q_start is not None:
        debug("step 1: returning to the post-calibration pose")
        return_to_start(robot, q_start)
    else:
        debug("step 1: moving to the center")
        move_to_center(robot, T_ee_tip, limits)
    print("\n10.4 - Flourish: planning the Mobius strip...")
    debug("step 2: planning")
    times, poses, theta, theta_dot, axis = plan_flourish(robot, T_ee_tip, limits, duration)
    print(f"Circle around {CENTER.tolist()}, radius {RADIUS} m, axis {axis}")
    debug(f"strip starts with tip at {fmt(poses[0][:3, 3])}, {len(times)} points over {duration:.0f} s")
    plot_mobius(poses)
    debug("step 3: moving to the start of the strip")
    move_to_pose(robot, poses[0] @ np.linalg.inv(T_ee_tip), limits, speed=0.2)
    plot_commands(times, theta, theta_dot, angular=True)
    debug("step 4: running the strip")
    return execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)