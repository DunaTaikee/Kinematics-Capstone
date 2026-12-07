import numpy as np

from milestone1.kinematics import forward_kinematics
from milestone2.tip_transform import skew
from milestone3.trajectory import trapezoidal_profile
from milestone3.slerp_trajectory import matrix_to_quaternion, quaternion_to_matrix, quaternion_slerp
from milestone3.trajectory_executor import execute_trajectory


KEYFRAMES = [
    ([0.0, 0.0, 0.08], [0.0, 0.0, 1.0], 30),
    ([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0),
]


def rotation(axis, degrees):
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    K = skew(a)
    th = np.radians(degrees)
    return np.eye(3) + np.sin(th) * K + (1.0 - np.cos(th)) * K @ K


def keyframe_poses(T_start):
    poses = [T_start]
    for offset, axis, angle in KEYFRAMES:
        T = np.eye(4)
        T[:3, :3] = rotation(axis, angle) @ T_start[:3, :3]
        T[:3, 3] = T_start[:3, 3] + np.asarray(offset, dtype=float)
        poses.append(T)
    return poses


def plan_flourish(T_start, segment_time, rate=100):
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


def flourish(robot, T_ee_tip, duration=6.0, q_start=None, allow_real=False):
    if q_start is not None:
        input("TA: move your saber away. Stand clear, then press Enter to return to the start pose...")
        robot.set_joint_targets(np.asarray(q_start, dtype=float), speed=0.3, wait=True)
    T_start = forward_kinematics(robot.joint_values) @ T_ee_tip
    segment_time = duration / len(KEYFRAMES)
    times, poses = plan_flourish(T_start, segment_time)
    print(f"\n10.4 - Flourish: rise 8 cm while turning 30 deg, then back ({times[-1]:.0f} s)")
    return execute_trajectory(robot, times, poses, T_ee_tip, allow_real=allow_real)