from pathlib import Path

import numpy as np

from xarm7_lib import Robot
from libcapstone import LightsaberDetector

from milestone1.differential_ik import move_cartesian
from milestone2.demo_hold import grasp, LIFT_M, OFFSETS
from milestone2.tip_transform import calibrate_tip_transform
from milestone3.flourish import flourish


SABER_COLOR = "green"
DURATION = 30.0
ALLOW_REAL = True
POSE_FILE = Path(__file__).with_name("flourish_start_pose.npy")


def save_current_pose(robot):
    q = np.asarray(robot.joint_values, dtype=float)
    np.save(POSE_FILE, q)
    print("Saved current pose (deg):", np.round(np.degrees(q), 1))
    if np.any(np.abs(q) > np.radians(300)):
        print("Warning: a joint is wound past 300 deg; the flourish may not plan from here")
    return q


def main():
    with Robot() as robot, LightsaberDetector() as detector:
        robot.register_visualizer(detector)

        if input("Is the robot already holding the saber? [y/N] ").strip().lower() != "y":
            grasp(robot)
            input("Check the jaws are holding the saber, then press Enter...")
            move_cartesian(robot, np.array([0, 0, LIFT_M, 0, 0, 0]))

        T_ee_tip = calibrate_tip_transform(robot, detector, SABER_COLOR, OFFSETS)
        print("T_ee_tip =")
        print(np.round(T_ee_tip, 4))

        while True:
            q_start = save_current_pose(robot)
            try:
                flourish(robot, T_ee_tip, duration=DURATION, q_start=q_start, allow_real=ALLOW_REAL)
                print("Flourish finished")
            except RuntimeError as error:
                print("Flourish stopped:", error)

            if input("Run the flourish again from wherever the arm is now? [y/N] ").strip().lower() != "y":
                break


if __name__ == "__main__":
    main()