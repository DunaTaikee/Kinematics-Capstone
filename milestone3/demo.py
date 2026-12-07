import numpy as np

from xarm7_lib import Robot
from libcapstone import LightsaberDetector

from milestone1.kinematics import forward_kinematics
from milestone1.differential_ik import move_cartesian
from milestone2.demo_hold import grasp, LIFT_M, OFFSETS
from milestone2.demo_ik_poses import move_to_pose
from milestone2.tip_transform import calibrate_tip_transform
from milestone2.plane import fit_plane, record_tip_points
from milestone3.section_10_1 import run_linear, run_slerp
from milestone3.stab import stab
from milestone3.parry import parry, slide_to
from milestone3.flourish import flourish



SABER_COLOR = "green"
SWEEP_COLOR = "red"
LINE_DIRECTION = (0, -1, 0)
ALLOW_REAL = True
STAB_TARGET = None


def move_tip_to(robot, T_ee_tip, point, limits):
    # Move the saber tip to a point, keeping the blade's current orientation.
    T_tip = forward_kinematics(robot.joint_values) @ T_ee_tip
    T_tip[:3, 3] = point
    move_to_pose(robot, T_tip @ np.linalg.inv(T_ee_tip), limits, speed=0.2)


def main():
    # Run the full demo: grasp, calibrate, sweep the plane, line, slerp, stab, parry, and flourish.
    with Robot() as robot, LightsaberDetector() as detector:
        robot.register_visualizer(detector)
        limits = robot.robot.position_limit + np.array([0.1, -0.1])

        grasp(robot)
        input("Check the jaws are holding the saber, then press Enter...")
        move_cartesian(robot, np.array([0, 0, LIFT_M, 0, 0, 0]))
        T_ee_tip = calibrate_tip_transform(robot, detector, SABER_COLOR, OFFSETS)
        print("T_ee_tip =")
        print(np.round(T_ee_tip, 4))
        q_home = np.asarray(robot.joint_values, dtype=float)

        input("Press Enter, then sweep the plane for 3 seconds...")
        points = record_tip_points(detector, SWEEP_COLOR, duration=3.0)
        n, d = fit_plane(points)
        center = points.mean(axis=0)
        print(f"Plane: {n[0]:.4f} x + {n[1]:.4f} y + {n[2]:.4f} z = {d:.4f}")
        detector.draw_plane(np.append(n, -d), center=center)

        print("\nMoving the tip onto the plane")
        u = np.asarray(LINE_DIRECTION, dtype=float)
        u = u - (u @ n) * n
        u = u / np.linalg.norm(u)
        tip_now = (forward_kinematics(robot.joint_values) @ T_ee_tip)[:3, 3]
        nearest = tip_now - (n @ tip_now - d) * n
        start = nearest - 0.16 * u
        distance = np.linalg.norm(start - tip_now)
        print(f"Sliding diagonally to the nearest point on the plane: {distance:.3f} m")
        try:
            slide_to(robot, T_ee_tip, start, max(3.0, distance / 0.08), allow_real=ALLOW_REAL)
        except RuntimeError as error:
            print(f"Straight slide not possible ({error}); trying a joint move to the same point")
            try:
                move_tip_to(robot, T_ee_tip, start, limits)
            except RuntimeError as error2:
                print(f"Nearest point not reachable ({error2}); using the middle of the sweep instead")
                move_tip_to(robot, T_ee_tip, center - 0.16 * u, limits)

        input("Press Enter to draw the line...")
        run_linear(robot, T_ee_tip, n, d, direction=LINE_DIRECTION, allow_real=ALLOW_REAL)

        input("Press Enter for the slerp arc...")
        run_slerp(robot, T_ee_tip, n, d, duration=10.0, allow_real=ALLOW_REAL)

        input("Press Enter for the stab...")
        stab(robot, T_ee_tip, target=STAB_TARGET, allow_real=ALLOW_REAL)

        input("Hold saber still in front of the robot, then press Enter...")
        parry(robot, detector, T_ee_tip, SWEEP_COLOR, allow_real=ALLOW_REAL)

        input("Press Enter for the flourish...")
        flourish(robot, T_ee_tip, duration=8.0, circle_duration=17.0, q_start=q_home, allow_real=ALLOW_REAL)
        input("Press Enter to finish...")


if __name__ == "__main__":
    main()