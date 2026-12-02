"""CPU check of the fetched MJCF in MuJoCo (no Isaac Sim): joint names, stand pose, 5 s stand hold, push recovery.
    python scripts/check_model.py            # needs: pip install mujoco numpy
Prints reference numbers (standing trunk height, foot spacing) to compare against the Isaac Sim import."""
import json, os, sys
import numpy as np, mujoco
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from microduck.model import ACTUATED, HOME, FEET, IMU_SITE, GAINS

m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "assets/mjcf/scene_walk.xml")); d = mujoco.MjData(m)
acts = [m.actuator(i).name for i in range(m.nu)]
joints = [m.joint(i).name for i in range(m.njnt)]
assert acts == ACTUATED or sorted(acts) == sorted(ACTUATED), f"actuator set differs from model.py:\n{acts}"
passive = [j for j in joints if j.startswith("passive")]
print(f"{m.nbody} bodies, {m.njnt} joints ({len(passive)} passive), {m.nu} actuators, mass {m.body_subtreemass[1]:.3f} kg")

k = m.key("STAND").id; mujoco.mj_resetDataKeyframe(m, d, k)
for i, a in enumerate(acts):    # upstream STAND keyframe must equal our HOME
    q = d.qpos[m.jnt_qposadr[m.actuator(i).trnid[0]]]
    assert abs(q - HOME[a]) < 2e-3, f"{a}: keyframe {q:.4f} != HOME {HOME[a]:.4f}"
def set_gains(g):   # MuJoCo position actuator = kp*(ctrl-q); passive damping on the joint; force cap per actuator
    for i, a in enumerate(acts):
        m.actuator_gainprm[i, 0] = g["kp"]; m.actuator_biasprm[i, 1] = -g["kp"]; m.actuator_biasprm[i, 2] = 0.0
        m.actuator_forcerange[i] = (-g["max_torque"][a], g["max_torque"][a]); m.actuator_forcelimited[i] = 1
        m.dof_damping[m.jnt_dofadr[m.actuator(i).trnid[0]]] = g["kd"]
def reset():
    mujoco.mj_resetDataKeyframe(m, d, k); d.ctrl[:] = [HOME[a] for a in acts]

set_gains(GAINS["real"]); reset()

def run(sec, push=None):
    zs, ups = [], []
    for s in range(int(sec / m.opt.timestep)):
        if push is not None and s == 0: d.qvel[0:2] += push
        mujoco.mj_step(m, d)
        zs.append(d.qpos[2]); ups.append(d.xmat[1].reshape(3, 3)[2, 2])
    return np.array(zs), np.array(ups)

zr, upr = run(3.0)
fall_real = float(np.argmax(upr < 0.7) * m.opt.timestep) if (upr < 0.7).any() else None
print(f"REAL gains (kp {GAINS['real']['kp']}): " + (f"falls at {fall_real:.2f} s without a policy (expected)" if fall_real else "holds"))
set_gains(GAINS["demo"]); reset()
z, up = run(5.0)
feet = [d.site(f).xpos.copy() for f in FEET]
ref = {"real_gains_fall_s": fall_real, "demo_kp": GAINS["demo"]["kp"], "trunk_z_mean": float(z[-500:].mean()), "trunk_z_min": float(z.min()), "uprightness_min": float(up.min()),
       "foot_spacing_y": float(abs(feet[0][1] - feet[1][1])), "imu_z": float(d.site(IMU_SITE).xpos[2]),
       "timestep": m.opt.timestep, "mass": float(m.body_subtreemass[1])}
ok = up.min() > 0.95
z2, up2 = run(3.0, push=np.array([0.15, 0.0]))
ref["push_0p15_uprightness_min"] = float(up2.min())
print(json.dumps(ref, indent=1))
print("DEMO-gain STAND HOLD", "OK" if ok else "FAILED", "| 0.15 m/s push:", "recovered" if up2.min() > 0.7 else "fell (expected without a policy)")
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
json.dump(ref, open(os.path.join(ROOT, "logs/mujoco_reference.json"), "w"), indent=1)
sys.exit(0 if ok else 1)
