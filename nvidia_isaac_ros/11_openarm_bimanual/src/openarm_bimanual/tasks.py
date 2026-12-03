"""Task samplers and success checks for the two bimanual tasks. Pure numpy (CPU-testable, no Isaac imports).

World frame = URDF root (robot body base): +x forward, +y left, +z up. The table top is TABLE_Z above the body base
(the arms hang from shoulders at z = 0.697 and only reach a pinch pose pitched ~30 deg down between z ~0.33 and
~0.50, see HISTORY 2026-12-03), so the robot stands on a lower platform than the table, like a person at a desk.

handover: an upright cylinder ("baton") stands on the left half of the table. The left hand pinches its upper part,
          lifts it and holds it at the meeting point in front of the robot; the right hand pinches its lower part,
          the left lets go, and the right hand stands it on a target spot on the right half.
lift:     an open tote (thin walls) stands in the middle, with a grip tab (6 x 4.5 cm, wall thickness) on top of each
          side wall. Each hand pinches its own tab, both lift it together by LIFT_H, hold, and put it back down.
"""
from dataclasses import dataclass

import numpy as np

TABLE_Z = 0.28                                   # table top above the body base, m
TABLE_CENTER, TABLE_SIZE = (0.45, 0.0), (0.60, 1.0)   # x/y of the table top rectangle (front edge at x = 0.15)
TASKS = ("handover", "lift")
INSTRUCTIONS = {"handover": "pass the {color} baton from the left hand to the right hand and stand it on the {mark}",
                "lift": "lift the {color} box with both hands"}
COLORS = {"red": (0.85, 0.08, 0.06), "green": (0.1, 0.7, 0.15), "blue": (0.08, 0.2, 0.9),
          "yellow": (0.95, 0.8, 0.1), "orange": (0.95, 0.45, 0.05), "purple": (0.5, 0.15, 0.7)}
MARKS = {"white square": (0.95, 0.95, 0.95), "black square": (0.08, 0.08, 0.08)}
# generalisation splits (stage 5): unseen colours are held out of training
SEEN_COLORS, UNSEEN_COLORS = ("red", "green", "blue", "yellow"), ("orange", "purple")
EVAL_SEED0 = 1000                                # training seeds < 1000, eval seeds 1000..


@dataclass
class Handover:
    xy: np.ndarray            # baton base centre on the table (left half)
    radius: float
    height: float
    place_xy: np.ndarray      # target spot on the right half
    color: str = "red"
    mark: str = "white square"
    kind: str = "handover"

    @property
    def grip_left(self):      # height above the baton's bottom where each hand pinches it
        return self.height - 0.03

    @property
    def grip_right(self):
        return 0.05     # fingers reach ~4 cm below the TCP at a 30 deg pitch: keeps them ~1.5 cm off the table

    def instruction(self):
        return INSTRUCTIONS["handover"].format(color=self.color, mark=self.mark)


@dataclass
class Lift:
    xy: np.ndarray            # tote centre on the table
    yaw: float                # tote yaw (rad); its side walls run along the tote's x axis
    size: np.ndarray          # outer (depth x, width y, height z), m
    wall: float = 0.012
    tab: tuple = (0.06, 0.045)   # grip tab on top of each side wall: length (along the wall), height above the rim
    mass: float = 0.4
    color: str = "blue"
    kind: str = "lift"

    def wall_center(self, side):
        """Rim midpoint of the left (+y) or right (-y) wall, world frame (the grip tab stands on it)."""
        s = 1.0 if side == "left" else -1.0
        c, si = np.cos(self.yaw), np.sin(self.yaw)
        off = s * (self.size[1] / 2 - self.wall / 2)
        return np.array([self.xy[0] - si * off, self.xy[1] + c * off, TABLE_Z + self.size[2]])

    def grip_point(self, side):
        """Where that hand's TCP pinches: the middle of its wall's grip tab, 3 cm above the rim. Pinching the wall
        itself below the rim would put the rear of the inner finger through the back wall at a 30 deg pitch."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        return self.wall_center(side) + np.array([TAB_FWD * c, TAB_FWD * s, 0.03])

    def instruction(self):
        return INSTRUCTIONS["lift"].format(color=self.color)


TAB_FWD = 0.015              # grip tabs sit 1.5 cm forward of the wall middle: keeps the hand housing off the back wall
LIFT_H = 0.10                 # lift task: raise the tote by this much
HOLD_S = 1.5                  # and hold it there this long (s)


def sample_handover(rng, colors=SEEN_COLORS):
    return Handover(xy=np.array([rng.uniform(0.28, 0.36), rng.uniform(0.12, 0.20)]),
                    radius=float(rng.uniform(0.018, 0.024)), height=float(rng.uniform(0.18, 0.20)),
                    place_xy=np.array([rng.uniform(0.28, 0.36), rng.uniform(-0.20, -0.12)]),
                    color=str(rng.choice(colors)), mark=str(rng.choice(list(MARKS))))


def sample_lift(rng, colors=SEEN_COLORS):
    return Lift(xy=np.array([rng.uniform(0.30, 0.36), rng.uniform(-0.02, 0.02)]), yaw=float(rng.uniform(-0.12, 0.12)),
                size=np.array([rng.uniform(0.13, 0.16), rng.uniform(0.22, 0.28), rng.uniform(0.05, 0.08)]),
                mass=float(rng.uniform(0.2, 0.6)), color=str(rng.choice(colors)))


def sample(kind, rng, colors=SEEN_COLORS):
    return {"handover": sample_handover, "lift": sample_lift}[kind](rng, colors)


# ---------------------------------------------------------------- success (the sim passes true object poses)
def handover_success(task, obj_pos, obj_up, left_holding, right_holding):
    """Baton stands on the mark (base within 3 cm, upright within 15 deg), neither hand holds it."""
    on_table = abs(obj_pos[2] - (TABLE_Z + task.height / 2)) < 0.01
    near = np.linalg.norm(np.asarray(obj_pos[:2]) - task.place_xy) < 0.03
    upright = float(np.dot(obj_up, [0, 0, 1])) > np.cos(np.radians(15))
    return bool(on_table and near and upright and not left_holding and not right_holding)


def lift_success(task, z_history, tilt_history, fps):
    """The tote's bottom was >= 0.8 * LIFT_H above the table for HOLD_S seconds in a row, tilted < 10 deg."""
    z0 = TABLE_Z + task.size[2] / 2
    ok = (np.asarray(z_history) - z0 > 0.8 * LIFT_H) & (np.asarray(tilt_history) < np.radians(10))
    need, run = int(HOLD_S * fps), 0
    for v in ok:
        run = run + 1 if v else 0
        if run >= need:
            return True
    return False
