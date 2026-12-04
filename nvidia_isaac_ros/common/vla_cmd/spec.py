"""Per-robot contract: command ranges, rates, state layout. One RobotSpec per project (src/<pkg>/vla.py)."""
from dataclasses import dataclass
import numpy as np

CMD_HZ = 10              # VLA command rate (the RL policy runs at 50 Hz underneath, holding the command)
IMG = 256                # SmolVLA input size
STATE_DIM = 12           # lin vel b (3), ang vel b (3), gravity b (3), last normalised command (3)
STATE_NAMES = tuple([f"lin_vel_{a}" for a in "xyz"] + [f"ang_vel_{a}" for a in "xyz"] +
                    [f"gravity_{a}" for a in "xyz"] + ["last_vx", "last_vy", "last_yaw"])
ACTION_NAMES = ("vx", "vy", "yaw")


@dataclass(frozen=True)
class RobotSpec:
    name: str
    vx_fwd: float            # m/s limits the RL policy was trained on
    vx_back: float
    vy: float                # 0 = non-holonomic (navbot): strafe instructions are not generated
    yaw: float               # rad/s
    env_layout: tuple = ("vx", "vy", "yaw")   # what the RL env's command vector holds, e.g. ("vx","yaw",0.065)
    cam_height: float = 0.12  # m, camera above the base
    cam_fov_deg: float = 90.0
    goal_radius: float = 0.35  # go-to success: base within this of the ball
    fall_up: float = 0.5       # body-z . world-z below this = fallen

    @property
    def holonomic(self):
        return self.vy > 0

    @property
    def scale(self):
        """Normalisation scale per axis: action = cmd / scale, so |action| <= 1 inside the range."""
        return np.array([max(self.vx_fwd, self.vx_back), self.vy if self.vy > 0 else 1.0, self.yaw])

    def clip_cmd(self, cmd):
        c = np.asarray(cmd, dtype=np.float64).copy()
        c[0] = np.clip(c[0], -self.vx_back, self.vx_fwd)
        c[1] = np.clip(c[1], -self.vy, self.vy)
        c[2] = np.clip(c[2], -self.yaw, self.yaw)
        return c

    def denormalise(self, a):
        """Model output in [-1,1]^3 -> physical (vx, vy, yaw), clipped to the trained range."""
        a = np.clip(np.nan_to_num(np.asarray(a, dtype=np.float64)), -1.0, 1.0)
        return self.clip_cmd(a * self.scale)

    def normalise(self, cmd):
        return np.clip(self.clip_cmd(cmd) / self.scale, -1.0, 1.0)

    def to_env_cmd(self, cmd):
        """Physical (vx, vy, yaw) -> the RL env's command vector (navbot: [vx, yaw, leg_length], no vy)."""
        c = self.clip_cmd(cmd)
        d = {"vx": c[0], "vy": c[1], "yaw": c[2]}
        return np.array([d[k] if isinstance(k, str) else float(k) for k in self.env_layout], dtype=np.float64)
