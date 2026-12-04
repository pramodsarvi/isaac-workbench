"""Isaac Lab body for the VLA env: the frozen RL walking policy (policies/policy.pt) driven by the VLA's velocity command.
NOT RUN (written without Isaac Sim). Needs a running Isaac Lab app (AppLauncher) BEFORE this module is imported.

Per VLA step (10 Hz): write the governed command into env.cmds.cmd, run the 50 Hz walking policy `sub` times.
Arena frame = env origin; the arena and markers are virtual (only in the observation image), the robot walks on flat
ground (--no-terrain). A termination by the RL env (base contact / tilt) is reported as status "fallen".
Reset pose comes from Isaac Lab's reset (random xy +-0.5 m, random yaw), so seeds fix the markers/task via torch.manual_seed
and the start pose, but bit-exact reproducibility is not claimed."""
import math

import numpy as np

from . import contract as C
from .env import Go2VlaEnv


class IsaacGo2Env(Go2VlaEnv):
    def __init__(self, policy_path, sub=5, dr=False, **kw):
        super().__init__(**kw)
        import torch
        from locorl.ppo import ActorCritic, Normalizer, Policy
        from go2_locomotion.lab_env import Go2Cfg, Go2Env
        from go2_locomotion.policy_cfg import PPO
        self.torch, self.sub = torch, sub
        cfg = Go2Cfg()
        cfg.scene.num_envs = 1
        cfg.episode_length_s = 1e4
        cfg.task.resample_s = 1e9
        cfg.disable_terrain()
        if not dr:
            cfg.disable_dr()
        self.env = Go2Env(cfg)
        D, A = cfg.observation_space, cfg.action_space
        self.pol = Policy(ActorCritic(D, A, PPO.hidden), Normalizer(D))
        self.pol.load_state_dict(torch.load(policy_path, map_location="cpu"))
        self.pol.to(self.env.device).eval()
        assert abs(self.dt - sub * cfg.task.dt) < 1e-6, f"VLA dt {self.dt} != {sub} x policy dt {cfg.task.dt}"
        self.obs, self.dead = None, False

    def _reset_body(self, rng):
        self.torch.manual_seed(int(rng.integers(2 ** 31)))
        self.obs = self.env.reset()[0]["policy"]
        self.env.cmds.cmd[:] = 0.0
        self.dead = False

    def _advance(self, cmd):
        t = self.torch
        self.env.cmds.cmd[:] = t.as_tensor(cmd, dtype=t.float32, device=self.env.device)
        for _ in range(self.sub):
            with t.no_grad():
                act = self.pol(self.obs)
            o, _, term, _, _ = self.env.step(act)
            self.obs = o["policy"]
            if bool(term.any()):
                self.dead = True            # the env auto-resets; the episode is over, do not read the new pose

    def _d(self, name):
        return self.env._d(name)[0].detach().cpu().numpy().astype(float)

    def _pose(self):
        p = self._d("root_pos_w")[:2] - self.env.scene.env_origins[0, :2].detach().cpu().numpy()
        q = self._d("root_quat_w")
        x, y, z, w = (q if self.env.v3 else (q[1], q[2], q[3], q[0]))       # v3 xyzw, pre-v3 wxyz (lab_env._reset_idx)
        return p, math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def _vel(self):
        v, w = self._d("root_lin_vel_b"), self._d("root_ang_vel_b")
        return float(v[0]), float(v[1]), float(w[2])

    def _tilt(self):
        return math.degrees(math.acos(float(np.clip(-self._d("projected_gravity_b")[2], -1, 1))))

    def _fallen(self):
        return self.dead
