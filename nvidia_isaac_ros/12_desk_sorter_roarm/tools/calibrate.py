"""Measure the sim <-> real joint mapping (config/calibration.yaml): real = sign * sim + offset, per joint.

  python tools/calibrate.py --serial /dev/cu.usbserial-XXXX      (or --http 192.168.4.1)
  python tools/calibrate.py --serial ... --verify                 afterwards: slow move to 3 poses using the new file

Walkthrough (run tools/probe_roarm.py first). Torque is switched OFF (T:210 cmd 0) so you can pose the arm by hand;
SUPPORT THE ARM before pressing Enter, it will sag. Two reference poses, each read 5x from T:105 feedback:

  Pose A  "L-shape forward":  base pointing straight forward (+x, away from you if you sit behind the arm),
          upper arm VERTICAL, forearm HORIZONTAL pointing forward, claw fully CLOSED.     sim q = [0, 0, pi/2, 0]
  Pose B  "reach left, flat": base turned 90 deg to the LEFT, upper arm HORIZONTAL pointing left (forward of the
          shoulder), forearm in line with it (arm straight), claw open so the jaw tips are 44 mm apart.
                                                                                          sim q = [-pi/2, -pi/2, 0, 0.6]
  (sim conventions from 02 roarm.kinematics FK: base + = right, shoulder + = lean back, elbow 0 = straight,
   gripper 0.6 = 4.4 cm jaw opening.)
Use a square / phone level app for vertical and horizontal; 2-3 degrees of error is fine for a start.
Each joint's sign and offset are fitted from A and B (calibration.fit_joint), compared with the defaults, and saved
(old file kept as calibration.yaml.bak). Torque goes back ON at the end.
"""
import argparse
import os
import shutil
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from desk_sorter.robot import roarm_protocol as P  # noqa: E402
from desk_sorter.robot.calibration import DEFAULT_PATH, JOINTS, Calibration, fit_joint  # noqa: E402

POSE_A = np.array([0.0, 0.0, np.pi / 2, 0.0])
POSE_B = np.array([-np.pi / 2, -np.pi / 2, 0.0, 0.6])

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--serial")
g.add_argument("--http")
ap.add_argument("--out", default=DEFAULT_PATH)
ap.add_argument("--verify", action="store_true", help="move slowly to check poses with the saved calibration")
args = ap.parse_args()

old = Calibration.load(args.out) if os.path.exists(args.out) else Calibration.load()
if args.serial:
    from desk_sorter.robot.roarm_real import RoArmSerial as Arm

    arm = Arm(args.serial, calibration=old)
else:
    from desk_sorter.robot.roarm_real import RoArmHTTP as Arm

    arm = Arm(args.http, calibration=old)


def read_avg(n=5):
    qs = []
    for _ in range(n):
        f = arm._query_feedback()
        if f is None:
            raise SystemExit("no feedback: run tools/probe_roarm.py first")
        qs.append(f["q_real"])
        time.sleep(0.1)
    qs = np.array(qs)
    if np.ptp(qs, 0).max() > 0.02:
        print("  warning: readings jitter by", np.round(np.ptp(qs, 0), 3), "- hold the arm still")
    return qs.mean(0)


def verify():
    from desk_sorter.robot import SafeRobot, home_pose
    from desk_sorter.app.tasks import Cell

    robot = SafeRobot(arm, Cell.load().safety)
    for name, q in (("home (survey)", home_pose()), ("L-shape forward", POSE_A), ("claw open", np.r_[POSE_A[:3], 0.9])):
        if input(f"move to {name} {np.round(q, 2)} slowly? [yes/N] ").strip() != "yes":
            continue
        robot.move_to(q, speed=0.3)
        print("  sim-convention feedback:", np.round(robot.get_joints(), 3), " does the pose look right?")
    robot.close()


try:
    if args.verify:
        verify()
        raise SystemExit(0)
    print(__doc__.split("Walkthrough")[1].split("Each joint")[0])
    if input("Torque OFF now (the arm goes limp: hold it). type 'yes': ").strip() != "yes":
        raise SystemExit("aborted")
    arm.torque(False)
    readings = {}
    for name, sim_q in (("A", POSE_A), ("B", POSE_B)):
        input(f"\nPut the arm in pose {name} (sim {np.round(sim_q, 3).tolist()}), hold still, press Enter...")
        readings[name] = read_avg()
        print(f"  real (firmware) reading: {np.round(readings[name], 4).tolist()}")
    input("\nMove the arm back to a safe resting pose and hold it; press Enter to switch torque ON...")
    arm.torque(True)
    sign, offset = [], []
    print("\njoint      sign  offset    default(sign, offset)")
    for i, j in enumerate(JOINTS):
        s, o = fit_joint(POSE_A[i], readings["A"][i], POSE_B[i], readings["B"][i])
        sign.append(s)
        offset.append(o)
        flag = "" if (s == old.sign[i] and abs(o - old.offset[i]) < 0.15) else "   <-- differs from the default"
        print(f"{j:9s} {s:+.0f}   {o:+.4f}   ({old.sign[i]:+.0f}, {old.offset[i]:+.4f}){flag}")
    new = Calibration(sign, offset, old.real_lower, old.real_upper, verified=True,
                      notes=f"measured {time.strftime('%Y-%m-%d')} with tools/calibrate.py; "
                            f"A={np.round(readings['A'], 4).tolist()} B={np.round(readings['B'], 4).tolist()}")
    if input("save? [yes/N] ").strip() == "yes":
        if os.path.exists(args.out):
            shutil.copy(args.out, args.out + ".bak")
        new.save(args.out, header="real = sign * sim + offset (rad). Written by tools/calibrate.py; "
                                  "old file: calibration.yaml.bak")
        print("saved", args.out, "- now run with --verify")
except KeyboardInterrupt:
    arm.command(P.emergency_stop())
    print("\nCtrl-C: T:0 emergency stop sent")
finally:
    arm.close()
