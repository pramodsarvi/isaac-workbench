"""First contact with a real RoArm-M2-S: check the JSON protocol before anything else moves the arm.

  python tools/probe_roarm.py --serial /dev/cu.usbserial-XXXX          read-only: feedback, sanity checks
  python tools/probe_roarm.py --http 192.168.4.1                       same over Wi-Fi (join the arm's AP first)
  python tools/probe_roarm.py --serial ... --move [--joint base --delta 0.05]
        + one tiny guarded move of ONE joint in the FIRMWARE convention (no calibration involved), slow,
          and back. Checks that T:102 moves, which direction is +, and that spd is in steps/s (not too fast).

Read-only part: T:105 feedback x3 (expect {"T":1051, "b","s","e","t", "x","y","z", "tor*"}), LED on/off (T:114)
as a visible "you are talking to the right device" check. Ctrl-C at any time sends T:0 (emergency stop).
Writes logs/probe_<time>.json with everything sent/received: attach it to HANDOFF.md when the IDs are confirmed.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from desk_sorter.robot import roarm_protocol as P  # noqa: E402
from desk_sorter.robot.calibration import JOINTS, Calibration  # noqa: E402

ap = argparse.ArgumentParser()
g = ap.add_mutually_exclusive_group(required=True)
g.add_argument("--serial")
g.add_argument("--http")
ap.add_argument("--move", action="store_true", help="also do one tiny guarded move")
ap.add_argument("--joint", default="base", choices=JOINTS)
ap.add_argument("--delta", type=float, default=0.05, help="rad (0.05 = 2.9 deg); max 0.15")
ap.add_argument("--spd", type=int, default=100, help="steps/s for the move (100 ~ 0.15 rad/s)")
ap.add_argument("--yes", action="store_true", help="do not ask before moving")
args = ap.parse_args()
args.delta = max(-0.15, min(0.15, args.delta))
report = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "protocol_source": P.SOURCE, "checks": {}, "io": []}

if args.serial:
    from desk_sorter.robot.roarm_real import RoArmSerial

    arm = RoArmSerial(args.serial, calibration=Calibration.load())
else:
    from desk_sorter.robot.roarm_real import RoArmHTTP

    arm = RoArmHTTP(args.http, calibration=Calibration.load())


def check(name, ok, info=""):
    report["checks"][name] = {"ok": bool(ok), "info": info}
    print(f"  [{'OK' if ok else 'FAIL'}] {name} {info}", flush=True)
    return ok


def fb():
    f = arm._query_feedback()
    report["io"].append({"sent": P.feedback(), "got": f})
    return f


try:
    print("1) feedback T:105 x3")
    f = None
    for i in range(3):
        f = fb()
        print("   ", f)
        time.sleep(0.2)
    if args.serial:
        print("   raw lines seen:", arm.recent_lines()[-5:])
    if not check("feedback reply T:1051 parsed", f is not None,
                 "" if f else "no parsable reply: wrong port/baud/IP, or the reply format differs (see raw lines)"):
        raise SystemExit(1)
    q = f["q_real"]
    cal = arm.cal
    in_range = all(cal.real_lower[i] - 0.1 <= q[i] <= cal.real_upper[i] + 0.1 for i in range(4))
    check("joint feedback inside firmware ranges", in_range, str([round(v, 3) for v in q]))
    check("joint feedback in radians (not degrees/steps)", max(abs(v) for v in q) < 7, "")
    print("   as sim convention (current calibration, verified=%s): %s" % (cal.verified,
          [round(v, 3) for v in cal.real_to_sim(q)]))

    print("2) LED on/off (T:114): watch the arm's LED")
    arm.command(P.led(255))
    time.sleep(0.8)
    arm.command(P.led(0))
    report["io"].append({"sent": [P.led(255), P.led(0)]})

    if args.move:
        j = JOINTS.index(args.joint)
        tgt = list(q)
        tgt[j] += args.delta
        cmd = P.joints_rad(*tgt, speed_rad_s=0.1)
        cmd["spd"] = max(P.MIN_SPD_STEPS, min(300, args.spd))
        print(f"3) guarded move: {args.joint} {q[j]:+.3f} -> {tgt[j]:+.3f} rad (firmware convention), "
              f"spd {cmd['spd']} steps/s\n   command: {P.encode(cmd)}")
        if not args.yes and input("   clear the arm's path, hand near power. type 'yes' to move: ").strip() != "yes":
            raise SystemExit("not moved")
        t0 = time.time()
        arm.command(cmd)
        time.sleep(abs(args.delta) * 4096 / 6.283 / cmd["spd"] + 1.5)
        f2 = fb()
        moved = f2["q_real"][j] - q[j] if f2 else float("nan")
        others = max(abs(f2["q_real"][i] - q[i]) for i in range(4) if i != j) if f2 else float("nan")
        check("T:102 moved the joint by ~delta", f2 is not None and abs(moved - args.delta) < 0.03,
              f"moved {moved:+.3f} rad for {args.delta:+.3f}")
        check("other joints stayed", f2 is not None and others < 0.05, f"max other change {others:.3f}")
        direction = input(f"   which way did {args.joint} move? (left/right/up/down/open/close, Enter to skip): ")
        report["observed_direction"] = {"joint": args.joint, "delta_real": args.delta, "answer": direction.strip()}
        back = P.joints_rad(*q, speed_rad_s=0.1)
        back["spd"] = cmd["spd"]
        arm.command(back)
        time.sleep(abs(args.delta) * 4096 / 6.283 / cmd["spd"] + 1.5)
        report["io"].append({"sent": [cmd, back], "seconds": time.time() - t0})
        print("   moved back")
    print("\nNext: record the observed direction in HANDOFF.md, then run tools/calibrate.py.")
except KeyboardInterrupt:
    arm.command(P.emergency_stop())
    print("\nCtrl-C: sent T:0 emergency stop (clear it with {'T':999} / the app's reset)")
finally:
    os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
    out = os.path.join(ROOT, "logs", f"probe_{time.strftime('%Y%m%d-%H%M%S')}.json")
    with open(out, "w") as fh:
        json.dump(report, fh, indent=1, default=str)
    print("report:", out)
    arm.close()
