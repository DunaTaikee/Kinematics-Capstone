import numpy as np

from milestone1.kinematics import forward_kinematics
from milestone2.demo_ik_poses import move_to_pose
from milestone2.tip_transform import rotation_between
from milestone3.trajectory import linear_trajectory
from milestone3.trajectory_executor import execute_trajectory
from milestone3.section_10_1 import plot_commands


MAX_DEPTH = 0.25


def current_tip_pose(robot, T_ee_tip):
    # Return the saber tip pose for the current joint angles.
    return forward_kinematics(robot.joint_values) @ T_ee_tip


def aim_at(robot, T_ee_tip, target, limits):
    # Turn the blade to point at the target, keeping the tip in place.
    T_tip = current_tip_pose(robot, T_ee_tip)
    to_target = np.asarray(target, dtype=float) - T_tip[:3, 3]
    R = rotation_between(T_tip[:3, 2], to_target)
    T_tip[:3, :3] = R @ T_tip[:3, :3]
    move_to_pose(robot, T_tip @ np.linalg.inv(T_ee_tip), limits, speed=0.2)


def plan_stab(T_start, depth, duration=2.0, hold=0.5, rate=100):
    # Plan a ramped push along the blade's own axis, a short hold, and a ramped retract.
    axis = T_start[:3, 2]
    p_start = T_start[:3, 3]
    p_end = p_start + depth * axis
    t_in, p_in, v_in = linear_trajectory(p_start, p_end, duration, rate)
    t_out, p_out, v_out = linear_trajectory(p_end, p_start, duration, rate)
    n_hold = int(round(hold * rate))
    t_hold = t_in[-1] + np.arange(1, n_hold + 1) / rate
    t_back = t_in[-1] + n_hold / rate + t_out[1:]
    times = np.concatenate([t_in, t_hold, t_back])
    positions = np.vstack([p_in, np.repeat(p_end[None], n_hold, axis=0), p_out[1:]])
    velocities = np.vstack([v_in, np.zeros((n_hold, 3)), v_out[1:]])
    poses = np.repeat(T_start[None], len(times), axis=0)
    poses[:, :3, 3] = positions
    return times, poses, (positions - p_start) @ axis, velocities @ axis


def stab(robot, T_ee_tip, target=None, depth=0.10, standoff=0.0,
         duration=2.0, allow_real=False):
    # Run the stab, aiming at a target first if one is given, and refuse depths beyond MAX_DEPTH.
    limits = robot.robot.position_limit + np.array([0.1, -0.1])
    if target is not None:
        aim_at(robot, T_ee_tip, target, limits)
        T_start = current_tip_pose(robot, T_ee_tip)
        depth = np.linalg.norm(np.asarray(target, dtype=float) - T_start[:3, 3]) - standoff
    else:
        T_start = current_tip_pose(robot, T_ee_tip)
    if not 0.0 < depth <= MAX_DEPTH:
        raise RuntimeError(f"Stab depth {depth:.3f} m is outside (0, {MAX_DEPTH}] m")
    times, poses, displacement, speed = plan_stab(T_start, depth, duration)
    print(f"\n10.2 - Stab: {depth:.3f} m along the blade")
    plot_commands(times, displacement, speed)
    return execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)