"""Waveshare RoArm-M2-S / M2-Pro JSON command table. THE ONLY PLACE command IDs and field names live.

###########################################################################################################
#  VERIFY ON FIRST CONNECTION (tools/probe_roarm.py) BEFORE TRUSTING ANY OF THIS.                         #
#                                                                                                         #
#  Source: Waveshare firmware github.com/waveshareteam/roarm_m2, RoArm-M2_example/json_cmd.h,             #
#  RoArm-M2_module.h, uart_ctrl.h, http_server.h, fetched 2026-12-04 (main branch). Your arm's firmware    #
#  may be older/newer than that branch, and the wiki (waveshare.com/wiki/RoArm-M2-S) may differ from it.  #
#  Nothing here has been sent to a real arm yet. In particular check:                                     #
#   * `spd` of T:102 is servo STEPS/s (4096 steps = 1 turn), NOT rad/s. Feetech ST servos treat 0 as      #
#     "maximum speed" - this driver never sends spd < MIN_SPD_STEPS.                                      #
#   * `acc` is the servo's acceleration register (0-254, x100 steps/s^2 on ST3215); 0 also means "max".   #
#   * firmware joint zeros/signs differ from the sim/URDF (see config/calibration.yaml):                  #
#       base + = left; shoulder + = leans forward; elbow + = down, pi/2 = forearm horizontal at init;     #
#       hand (gripper): ~3.14 = closed/grab, ~1.57 = open/release, servo clamp 700..3396 steps.           #
#   * T:105 answers with {"T":1051, x,y,z (mm), b,s,e,t (rad), torB,torS,torE,torH}; over serial the      #
#     answer is one JSON line; over HTTP it is the body of GET /js?json=... .                             #
#   * T:0 sets the firmware emergency flag; T:999 clears it. Whether T:0 also drops torque: VERIFY.        #
###########################################################################################################
"""
import json
import math

SOURCE = "github.com/waveshareteam/roarm_m2 RoArm-M2_example/json_cmd.h (fetched 2026-12-04)"
VERIFIED_ON_HARDWARE = False    # flip (and note the firmware version in HANDOFF.md) after tools/probe_roarm.py passes

SERIAL_BAUD = 115200
HTTP_PATH = "/js?json="          # http://<ip>/js?json={"T":105}; AP mode default ip 192.168.4.1
STEPS_PER_REV = 4096
MIN_SPD_STEPS = 50               # never 0 (= max speed on ST servos)
MAX_SPD_STEPS = 2000             # hard cap regardless of what the safety layer allows
DEFAULT_ACC = 10

# id, example (verbatim from json_cmd.h), meaning/units. Only the ones marked used=True are sent by this code.
COMMANDS = {
    "EMERGENCY_STOP":   dict(T=0, used=True, example={"T": 0}, doc="set firmware emergency flag, stop motion"),
    "RESET_EMERGENCY":  dict(T=999, used=True, example={"T": 999}, doc="clear the emergency flag"),
    "MOVE_INIT":        dict(T=100, used=False, example={"T": 100}, doc="all servos to middle (init) pose, no interp."),
    "SINGLE_JOINT_RAD": dict(T=101, used=False, example={"T": 101, "joint": 0, "rad": 0, "spd": 0, "acc": 10},
                             doc="joint 1 base(+left) 2 shoulder(+down) 3 elbow(+down) 4 hand(+grab); spd steps/s"),
    "JOINTS_RAD":       dict(T=102, used=True,
                             example={"T": 102, "base": 0, "shoulder": 0, "elbow": 1.57, "hand": 1.57, "spd": 0,
                                      "acc": 10},
                             doc="all joints absolute, radians, firmware convention; spd steps/s, acc register"),
    "XYZT_GOAL":        dict(T=104, used=False, example={"T": 104, "x": 235, "y": 0, "z": 234, "t": 3.14, "spd": 0.25},
                             doc="cartesian goal in mm (firmware IK, interpolated). Not used: we use our own IK"),
    "FEEDBACK":         dict(T=105, used=True, example={"T": 105},
                             doc="-> {T:1051, x,y,z mm, b,s,e,t rad, torB,torS,torE,torH}"),
    "HAND_RAD":         dict(T=106, used=False, example={"T": 106, "cmd": 3.14, "spd": 0, "acc": 0},
                             doc="gripper only: 1.57 release, 3.14 grab"),
    "GRAB_TORQUE":      dict(T=107, used=False, example={"T": 107, "tor": 200}, doc="gripper torque limit"),
    "DYNAMIC_ADAPT":    dict(T=112, used=False, example={"T": 112, "mode": 1, "b": 60, "s": 110, "e": 50, "h": 50},
                             doc="per-joint torque limits (compliance); mode 0 resets to 1000"),
    "LED":              dict(T=114, used=True, example={"T": 114, "led": 255}, doc="LED 0..255 (probe uses it as a "
                                                                                   "harmless 'are you there' command)"),
    "JOINTS_DEG":       dict(T=122, used=False, example={"T": 122, "b": 0, "s": 0, "e": 90, "h": 180, "spd": 10,
                                                         "acc": 10}, doc="all joints in degrees, spd deg/s"),
    "TORQUE":           dict(T=210, used=True, example={"T": 210, "cmd": 0}, doc="torque lock 0 off (limp) / 1 on"),
}
FEEDBACK_REPLY_T = 1051


def T(name):
    return COMMANDS[name]["T"]


def rad_s_to_steps(speed_rad_s):
    s = int(round(abs(speed_rad_s) * STEPS_PER_REV / (2 * math.pi)))
    return max(MIN_SPD_STEPS, min(MAX_SPD_STEPS, s))


def joints_rad(base, shoulder, elbow, hand, speed_rad_s, acc=DEFAULT_ACC):
    """T:102 in FIRMWARE convention (convert with Calibration.sim_to_real first)."""
    for v in (base, shoulder, elbow, hand):
        if not math.isfinite(v):
            raise ValueError("non-finite joint")
    return {"T": T("JOINTS_RAD"), "base": round(base, 4), "shoulder": round(shoulder, 4), "elbow": round(elbow, 4),
            "hand": round(hand, 4), "spd": rad_s_to_steps(speed_rad_s), "acc": int(max(1, min(254, acc)))}


def feedback():
    return {"T": T("FEEDBACK")}


def emergency_stop():
    return {"T": T("EMERGENCY_STOP")}


def reset_emergency():
    return {"T": T("RESET_EMERGENCY")}


def torque(on):
    return {"T": T("TORQUE"), "cmd": 1 if on else 0}


def led(level):
    return {"T": T("LED"), "led": int(max(0, min(255, level)))}


def encode(cmd):
    return json.dumps(cmd, separators=(",", ":"))


def parse_feedback(msg):
    """dict or JSON text -> {"q_real": [b, s, e, t] rad (firmware convention), "xyz_mm": [...], "torque": [...]}
    or None if it is not a feedback message."""
    if isinstance(msg, (str, bytes)):
        try:
            msg = json.loads(msg)
        except (ValueError, TypeError):
            return None
    if not isinstance(msg, dict) or msg.get("T") != FEEDBACK_REPLY_T:
        return None
    try:
        q = [float(msg[k]) for k in ("b", "s", "e", "t")]
    except (KeyError, TypeError, ValueError):
        return None
    return {"q_real": q, "xyz_mm": [float(msg.get(k, "nan")) for k in ("x", "y", "z")],
            "torque": [msg.get(k) for k in ("torB", "torS", "torE", "torH")]}
