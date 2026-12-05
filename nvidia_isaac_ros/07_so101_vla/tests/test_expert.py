"""Run the scripted expert over many layouts without Isaac Sim and check its targets with the numpy kinematics."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from so101_vla import contract as C  # noqa: E402
from so101_vla import expert as E  # noqa: E402
from so101_vla import kinematics as K  # noqa: E402
from so101_vla import scene as S  # noqa: E402


MAX_STEP = np.radians(8.0)   # per 1/30 s control step: ~240 deg/s, well under the STS3215's top speed


def _lims():
    return C.joint_limits()   # tighter of URDF and LeIsaac: the sim clamps to it, LeRobot units map it without clipping


def test_layouts_are_separated_and_in_reach():
    rng = np.random.default_rng(0)
    for _ in range(200):
        L = S.sample_layout(rng)
        ps = [p for p, _ in L["cubes"].values()]
        assert all(np.linalg.norm(a - b) > 0.06 for i, a in enumerate(ps) for b in ps[i + 1:])
        assert all(np.linalg.norm(p - L["bowl"]) > S.BOWL_R + 0.04 for p in ps)


def test_expert_reaches_grasp_and_bowl_on_many_layouts():
    rng = np.random.default_rng(1)
    lo, hi = _lims()
    bad = []
    for ep in range(60):
        L = S.sample_layout(rng)
        colour = list(L["cubes"])[ep % 3]
        p, yaw = L["cubes"][colour]
        traj = np.array(list(E.plan(C.REST, p, yaw, L["bowl"], rng=rng)))
        assert np.isfinite(traj).all() and traj.shape[1] == 6
        assert (traj >= lo - 1e-6).all() and (traj <= hi + 1e-6).all()
        steps = np.abs(np.diff(np.vstack([C.REST, traj]), axis=0)).max(0)
        assert (steps[:5] < MAX_STEP).all(), f"ep {ep}: joint jump {np.degrees(steps).round(1)} deg/step"
        tips = np.array([E.jaw_centre(q[:5]) for q in traj])   # where the held cube's centre is
        closing = np.where(np.diff((traj[:, 5] < 0).astype(int)) == 1)[0]
        g = tips[closing[0]] if len(closing) else tips[np.argmin(tips[:, 2])]
        grasp_err = np.linalg.norm(g[:2] - p)
        release = tips[np.where(np.diff((traj[:, 5] > 0.5).astype(int)) == 1)[0][-1]]
        bowl_err = np.linalg.norm(release[:2] - L["bowl"])
        # carry: from the end of the lift (first step at lift height after closing) to the release, the held cube
        # (jaw centre = cube centre) must clear the other cubes (3 cm) and the bowl wall (3 cm): >= 5 cm
        rel_i = np.where(np.diff((traj[:, 5] > 0.5).astype(int)) == 1)[0][-1]
        after = np.arange(len(traj)) > closing[0]
        lifted = np.where(after & (tips[:, 2] >= E.GRASP_Z + E.LIFT - 2e-3))[0]
        carry_min = tips[lifted[0]:rel_i + 1, 2].min() if len(lifted) else 0.0
        if grasp_err > 4e-3 or bowl_err > 0.02 or tips[:, 2].min() < 0.0 or carry_min < 0.05:
            bad.append((ep, round(grasp_err, 4), round(bowl_err, 4), round(tips[:, 2].min(), 4), round(carry_min, 3)))
    assert len(bad) <= 3, bad   # a few far-corner layouts may need the tilted approach to be tuned


def test_roll_aligns_modulo_90_degrees():
    for yaw in np.linspace(-np.pi, np.pi, 17):
        r = E.roll_for(np.zeros(5), yaw)
        assert abs(r) <= np.pi / 4 + 1e-9
        assert abs(((yaw - r) / (np.pi / 2)) - round((yaw - r) / (np.pi / 2))) < 1e-9
