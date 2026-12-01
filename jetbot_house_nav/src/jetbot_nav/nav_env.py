"""Fast batched 2D navigation env (torch, GPU) mirroring the Isaac Sim house + Jetbot + 2D LiDAR.

obs (41): 36 lidar ranges /MAX_R (10 deg bins, 0 deg = forward, CCW), goal dist/5, cos/sin goal bearing,
          prev v/V_MAX, prev w/W_MAX.   action in [-1,1]^2 -> (v, w).
"""
import math

import torch

from jetbot_nav.house_layout import furniture_boxes, walls

K = 36                   # lidar bins
SUB = 3                  # rays per bin (min-pooled), like the real sensor's many beams per sector
MAX_R = 2.5              # policy range cap (real sensor sees the floor at ~2.9 m because of its -2 deg tilt)
V_MAX, V_MIN, W_MAX = 0.30, -0.05, 1.5
DT = 0.1                 # policy rate = lidar rate (10 Hz)
ROBOT_R = 0.12
GOAL_TOL = 0.25
MAX_STEPS = 500
OBS_DIM = K + 5


class NavEnv:
    def __init__(self, n, device="cuda", seed=0, noise=0.02):
        self.n, self.dev, self.noise = n, device, noise
        self.g = torch.Generator(device=device).manual_seed(seed)
        w = [(cx, cy, sx, sy) for _, cx, cy, sx, sy, _ in walls()]
        self.walls = torch.tensor([[cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2] for cx, cy, sx, sy in w],
                                  device=device)
        ang = (torch.arange(K * SUB, device=device) + 0.5) * (2 * math.pi / (K * SUB)) - (math.pi / (K * SUB))
        self.ray_ang = ang  # bin b covers [b*10, (b+1)*10) deg
        self.reset_all()

    # ---- geometry ----
    def _uniform(self, a, b):
        if a == b:
            return torch.zeros(self.n, device=self.dev)
        return a + (b - a) * torch.rand(self.n, device=self.dev, generator=self.g)

    def _new_layouts(self, idx=None):
        f = furniture_boxes(self._uniform)
        fb = torch.stack([torch.stack([cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2], -1)
                          if torch.is_tensor(cx) else torch.tensor([cx - sx / 2, cy - sy / 2, cx + sx / 2, cy + sy / 2],
                                                                   device=self.dev).expand(self.n, 4)
                          for _, cx, cy, sx, sy, _ in f], 1)  # [n, F, 4]
        return fb

    def set_boxes(self):
        w = self.walls.unsqueeze(0).expand(self.n, -1, -1)
        self.boxes = torch.cat([w, self.furn], 1)  # [n, B, 4]

    def collides(self, p, extra=ROBOT_R):
        b = self.boxes
        inside = (p[:, None, 0] > b[..., 0] - extra) & (p[:, None, 0] < b[..., 2] + extra) & \
                 (p[:, None, 1] > b[..., 1] - extra) & (p[:, None, 1] < b[..., 3] + extra)
        return inside.any(1)

    def raycast(self, p, th):
        """p [n,2], th [n] -> ranges [n, K*SUB] (MAX_R where nothing hit)."""
        a = th[:, None] + self.ray_ang[None]
        d = torch.stack([a.cos(), a.sin()], -1)  # [n,R,2]
        d = torch.where(d.abs() < 1e-6, torch.full_like(d, 1e-6), d)
        b = self.boxes[:, None]  # [n,1,B,4]
        o = p[:, None, None]     # [n,1,1,2]
        dd = d[:, :, None]       # [n,R,1,2]
        t1 = (b[..., 0:2] - o) / dd
        t2 = (b[..., 2:4] - o) / dd
        tmin = torch.minimum(t1, t2).amax(-1)
        tmax = torch.maximum(t1, t2).amin(-1)
        hit = (tmax >= tmin) & (tmin > 0)
        t = torch.where(hit, tmin, torch.full_like(tmin, MAX_R))
        return t.amin(-1).clamp(max=MAX_R)

    def lidar(self):
        r = self.raycast(self.pos, self.th)
        r = r.view(self.n, K, SUB).amin(-1)
        if self.noise:
            r = (r + self.noise * torch.randn_like(r)).clamp(0.05, MAX_R)
        return r

    # ---- episodes ----
    def _sample_free(self, m):
        """m free points (fully vectorised rejection sampling, uses current boxes of the first m envs)."""
        out = torch.zeros(m, 2, device=self.dev)
        ok = torch.zeros(m, dtype=torch.bool, device=self.dev)
        for _ in range(50):
            c = torch.stack([(torch.rand(m, device=self.dev, generator=self.g) * 2 - 1) * 4.6,
                             (torch.rand(m, device=self.dev, generator=self.g) * 2 - 1) * 3.6], -1)
            free = ~self.collides_at(c, 0.3)
            take = free & ~ok
            out[take] = c[take]
            ok |= take
            if ok.all():
                break
        return out

    def collides_at(self, c, extra):
        b = self.boxes
        inside = (c[:, None, 0] > b[..., 0] - extra) & (c[:, None, 0] < b[..., 2] + extra) & \
                 (c[:, None, 1] > b[..., 1] - extra) & (c[:, None, 1] < b[..., 3] + extra)
        return inside.any(1)

    def reset_all(self):
        self.furn = self._new_layouts()
        self.set_boxes()
        self.pos = torch.zeros(self.n, 2, device=self.dev)
        self.th = torch.zeros(self.n, device=self.dev)
        self.goal = torch.zeros(self.n, 2, device=self.dev)
        self.v = torch.zeros(self.n, device=self.dev)
        self.w = torch.zeros(self.n, device=self.dev)
        self.steps = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self._respawn(torch.ones(self.n, dtype=torch.bool, device=self.dev))
        return self.obs()

    def _respawn(self, m):
        idx = m.nonzero().squeeze(-1)
        if idx.numel() == 0:
            return
        # new furniture layout for those envs too (domain randomisation)
        nf = self._new_layouts()
        self.furn[idx] = nf[idx]
        self.set_boxes()
        full_s, full_g = self._sample_free(self.n), self._sample_free(self.n)
        # goal 1..6 m from start: resample those that are too close by taking a different candidate
        far = (full_s - full_g).norm(dim=-1)
        bad = far < 1.0
        full_g[bad] = self._sample_free(self.n)[bad]
        self.pos[idx] = full_s[idx]
        self.goal[idx] = full_g[idx]
        self.th[idx] = (torch.rand(idx.numel(), device=self.dev, generator=self.g) * 2 - 1) * math.pi
        self.v[idx] = 0
        self.w[idx] = 0
        self.steps[idx] = 0
        self.prev_dist = (self.goal - self.pos).norm(dim=-1)

    def obs(self):
        d = self.goal - self.pos
        dist = d.norm(dim=-1)
        bear = torch.atan2(d[:, 1], d[:, 0]) - self.th
        r = self.lidar() / MAX_R
        return torch.cat([r, (dist / 5).clamp(max=1.5)[:, None], bear.cos()[:, None], bear.sin()[:, None],
                          (self.v / V_MAX)[:, None], (self.w / W_MAX)[:, None]], -1)

    def step(self, act):
        act = act.clamp(-1, 1)
        v_cmd = V_MIN + (act[:, 0] + 1) * 0.5 * (V_MAX - V_MIN)
        w_cmd = act[:, 1] * W_MAX
        self.v = self.v + 0.6 * (v_cmd - self.v)   # first-order wheel lag
        self.w = self.w + 0.6 * (w_cmd - self.w)
        self.th = self.th + self.w * DT
        self.pos = self.pos + torch.stack([self.th.cos(), self.th.sin()], -1) * (self.v * DT)[:, None]
        self.steps += 1
        dist = (self.goal - self.pos).norm(dim=-1)
        col = self.collides(self.pos)
        reached = dist < GOAL_TOL
        timeout = self.steps >= MAX_STEPS
        o_min = self.raycast(self.pos, self.th).view(self.n, K, SUB).amin((-1, -2))
        rew = 3.0 * (self.prev_dist - dist) - 0.01 - 0.02 * self.w.abs() / W_MAX \
              - 0.1 * ((0.35 - o_min).clamp(min=0) / 0.35) + 10.0 * reached - 10.0 * col
        self.prev_dist = dist
        done = col | reached | timeout
        info = {"success": reached.float(), "collision": col.float(), "timeout": (timeout & ~reached & ~col).float()}
        self._respawn(done)
        return self.obs(), rew, done, info
