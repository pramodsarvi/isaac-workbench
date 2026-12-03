"""How far is the SLAM pose from the truth?   python3 tools/slam_error.py logs/gt_pose.csv logs/slam_pose.csv

Both files: t,x,y,yaw (sim time). The SLAM map frame starts wherever the robot started, so the SLAM track is first
aligned to the true track with the best 2D rotation + translation (least squares), then compared at matching times.
Reports ATE (RMS position error after alignment), max error, final drift, and heading RMS. numpy only (CPU-tested).
"""
import json
import sys

import numpy as np


def load(path):
    a = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    return a[np.argsort(a[:, 0])]


def match(gt, est, max_dt=0.06):
    """Pairs at the estimate's timestamps: gt interpolated (yaw unwrapped). Drops estimates outside gt's time range."""
    ok = (est[:, 0] >= gt[0, 0]) & (est[:, 0] <= gt[-1, 0])
    est = est[ok]
    yaw = np.unwrap(gt[:, 3])
    g = np.stack([est[:, 0]] + [np.interp(est[:, 0], gt[:, 0], c) for c in (gt[:, 1], gt[:, 2], yaw)], 1)
    near = np.min(np.abs(gt[:, 0][None, :] - est[:, 0][:, None]), 1) <= max_dt if len(gt) < 20000 else np.ones(len(est), bool)
    return g[near], est[near]


def align_se2(src, dst):
    """R, t minimising |R src + t - dst| (Umeyama/Kabsch in 2D, no scale)."""
    ms, md = src.mean(0), dst.mean(0)
    H = (src - ms).T @ (dst - md)
    U, _, Vt = np.linalg.svd(H)
    D = np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, md - R @ ms


def errors(gt, est):
    g, e = match(gt, est)
    if len(g) < 3:
        raise ValueError(f"only {len(g)} matching timestamps: are both logs in sim time and from the same run?")
    R, t = align_se2(e[:, 1:3], g[:, 1:3])
    p = e[:, 1:3] @ R.T + t
    d = np.linalg.norm(p - g[:, 1:3], axis=1)
    dyaw = (e[:, 3] + np.arctan2(R[1, 0], R[0, 0]) - g[:, 3] + np.pi) % (2 * np.pi) - np.pi
    path = float(np.sum(np.linalg.norm(np.diff(g[:, 1:3], axis=0), axis=1)))
    return {"pairs": int(len(g)), "path_m": round(path, 2), "ate_rmse_m": round(float(np.sqrt(np.mean(d ** 2))), 4),
            "max_err_m": round(float(d.max()), 4), "final_err_m": round(float(d[-1]), 4),
            "drift_pct": round(100 * float(d[-1]) / path, 3) if path > 0 else None,
            "yaw_rmse_deg": round(float(np.degrees(np.sqrt(np.mean(dyaw ** 2)))), 3)}


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    r = errors(load(sys.argv[1]), load(sys.argv[2]))
    print(json.dumps(r, indent=1))
    if len(sys.argv) > 3:
        json.dump(r, open(sys.argv[3], "w"), indent=1)
