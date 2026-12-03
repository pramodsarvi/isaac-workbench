"""Isaac Sim scene: N Crazyflies, controller + mixer -> body wrench applied every physics step.
NOT RUN YET (written without Isaac Sim / GPU). Isaac imports are lazy: `SwarmMission` (pure numpy) is importable and
tested on CPU; `IsaacSwarm` needs a running SimulationApp.

Force application choice: isaacsim.core.prims.RigidPrim (one batched view over all N drone bodies) and
`apply_forces_and_torques_at_pos(forces, torques, is_global=True)` every physics step. We rotate the body-frame
thrust [0,0,T] and torque tau to world frame ourselves (R @ .) and pass is_global=True, so we do not depend on the
local-frame convention of the API. Forces are applied at the centre of mass (positions=None), which is exactly the
Menagerie model (body-level thrust + moments at the `actuation` site at the body origin). Rejected: per-rotor forces
(4 forces at the motor positions) - equivalent for thrust/roll/pitch but the yaw reaction torque still needs a torque,
so it buys nothing; PhysxForceAPI prims - per-prim USD attributes, slower to update for N drones and acceleration/force
mode semantics differ; articulations - a single free body has no joints to drive.
"""
import numpy as np
from . import params as P
from .controller import CascadedPID
from .dynamics import quat_to_rot
from .mixer import motors_from_wrench, wrench_from_motors
from .swarm import Avoidance, WaypointSequencer, assign, formation, square


class SwarmMission:
    """Decides each drone's setpoint. mode: hover | waypoints | formation. Returns per drone either
    ('pos', target, yaw) or ('vel', v_sp, yaw)."""
    def __init__(self, mode, starts, hover_z=1.0, shapes=("line", "triangle", "circle", "v"), spacing=0.5,
                 hold=4.0, min_sep=0.25):
        self.mode, self.n = mode, len(starts)
        self.starts = np.asarray(starts, float)
        self.hover = self.starts + np.array([0, 0, hover_z])
        if mode == "waypoints":
            # each drone flies its own 0.8 m square around its spawn point (no shared airspace)
            self.seqs = [WaypointSequencer([tuple(h)] + square(0.8, h[2], h[:2]) + [tuple(h)], radius=0.08, hold=0.3,
                                           loop=True) for h in self.hover]
        if mode == "formation":
            self.shapes, self.spacing, self.hold = list(shapes), spacing, hold
            self.center = np.r_[self.starts[:, :2].mean(0), hover_z]
            self.avoid = Avoidance(min_sep=min_sep)
            self.k, self.t_shape, self.switches, self.goals = -1, 0.0, 0, self.hover.copy()

    def _next_shape(self, pos):
        self.k = (self.k + 1) % len(self.shapes)
        slots = formation(self.shapes[self.k], self.n, self.spacing, self.center)
        self.goals = slots[assign(pos, slots)]
        self.t_shape, self.switches = 0.0, self.switches + 1
        print(f"[mission] formation -> {self.shapes[self.k]}")

    def setpoints(self, pos, t, dt):
        if self.mode == "hover":
            return [("pos", h, 0.0) for h in self.hover]
        if self.mode == "waypoints":
            out = []
            for s, p in zip(self.seqs, pos):
                tgt, yaw = s.update(p, dt); out.append(("pos", tgt, yaw))
            return out
        # formation: take off to hover first (3 s), then hold each shape `hold` s once all slots are reached (within 8 cm) and move to the next
        if t < 3.0:
            return [("pos", h, 0.0) for h in self.hover]
        reached = np.all(np.linalg.norm(pos - self.goals, axis=1) < 0.08)
        self.t_shape = self.t_shape + dt if reached else 0.0      # time spent holding the finished shape
        if self.k < 0 or self.t_shape > self.hold:
            self._next_shape(pos)
        v = self.avoid.velocities(pos, self.goals)
        return [("vel", vi, 0.0) for vi in v]


def spawn_grid(n, spacing=0.6):
    cols = int(np.ceil(np.sqrt(n)))
    return np.array([[(i % cols) * spacing, (i // cols) * spacing, 0.03] for i in range(n)], float)


class IsaacSwarm:
    """Builds the scene in an existing World and registers the control physics callback."""
    def __init__(self, world, n, mission_mode, usd_path=None, physics_hz=500):
        self.world, self.n, self.dt = world, n, 1.0 / physics_hz
        self.starts = spawn_grid(n)
        self.ctrls = [CascadedPID() for _ in range(n)]
        self.mission = SwarmMission(mission_mode, self.starts)
        self.t, self.min_dist = 0.0, np.inf
        self.body_paths = [self._spawn(i, usd_path) for i in range(n)]
        from isaacsim.core.prims import RigidPrim
        self.view = RigidPrim(prim_paths_expr=self.body_paths, name="crazyflies")
        world.scene.add(self.view)

    def _spawn(self, i, usd_path):
        """Reference the imported USD (or build a primitive stand-in) at /World/cf_i; return the rigid body path."""
        import omni.usd
        from pxr import Gf, UsdGeom, UsdPhysics, Sdf
        stage = omni.usd.get_context().get_stage()
        root = f"/World/cf_{i}"
        x, y, z = self.starts[i]
        if usd_path:
            from isaacsim.core.utils.stage import add_reference_to_stage
            add_reference_to_stage(usd_path=usd_path, prim_path=root)
            UsdGeom.XformCommonAPI(stage.GetPrimAtPath(root)).SetTranslate(Gf.Vec3d(x, y, z))
            for pr in iter_prims(stage.GetPrimAtPath(root)):
                if pr.HasAPI(UsdPhysics.RigidBodyAPI):
                    return pr.GetPath().pathString
            raise RuntimeError(f"no rigid body under {root} in {usd_path}")
        # stand-in: 9 x 9 x 3 cm box body + four rotor discs, identified mass / inertia
        xf = UsdGeom.Xform.Define(stage, root)
        xf.AddTranslateOp().Set(Gf.Vec3d(x, y, z))
        body = UsdGeom.Cube.Define(stage, root + "/body")
        body.CreateSizeAttr(1.0); body.AddScaleOp().Set(Gf.Vec3f(0.065, 0.065, 0.02))
        for k, mp in enumerate(P.MOTOR_POS):
            c = UsdGeom.Cylinder.Define(stage, f"{root}/rotor_{k}")
            c.CreateRadiusAttr(0.023); c.CreateHeightAttr(0.004)
            c.AddTranslateOp().Set(Gf.Vec3d(float(mp[0]), float(mp[1]), 0.015))
            c.CreateDisplayColorAttr([(0.8, 0.2, 0.2) if k in (0, 3) else (0.2, 0.2, 0.2)])  # red = front
        prim = xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        UsdPhysics.CollisionAPI.Apply(body.GetPrim())
        m = UsdPhysics.MassAPI.Apply(prim)
        m.CreateMassAttr(P.MASS); m.CreateDiagonalInertiaAttr(Gf.Vec3f(*[float(v) for v in P.INERTIA.diagonal()]))
        m.CreateCenterOfMassAttr(Gf.Vec3f(0, 0, 0))
        return root

    def on_physics_step(self, dt):
        pos, quat = self.view.get_world_poses()                       # (n,3), (n,4) wxyz
        lin, ang = self.view.get_linear_velocities(), self.view.get_angular_velocities()   # world frame
        pos, quat, lin, ang = (np.asarray(x.cpu() if hasattr(x, "cpu") else x, float) for x in (pos, quat, lin, ang))
        sps = self.mission.setpoints(pos, self.t, dt)
        F, Tq = np.zeros((self.n, 3)), np.zeros((self.n, 3))
        for i in range(self.n):
            R = quat_to_rot(quat[i])
            w_body = R.T @ ang[i]                                     # TODO verify units are rad/s on first run
            kind, val, yaw = sps[i]
            kw = dict(target=val) if kind == "pos" else dict(vel_sp=val)
            _, thrust, tau = self.ctrls[i].update(pos[i], lin[i], quat[i], w_body, dt, yaw_sp=yaw, **kw)
            w = wrench_from_motors(motors_from_wrench(thrust, tau)[0])   # wrench the saturated motors produce
            F[i] = R @ np.array([0, 0, w[0]]); Tq[i] = R @ w[1:]
        self.view.apply_forces_and_torques_at_pos(forces=F, torques=Tq, is_global=True)
        self.t += dt
        if self.n > 1:
            d = np.linalg.norm(pos[:, None] - pos[None], axis=-1) + np.eye(self.n) * 1e9
            self.min_dist = min(self.min_dist, float(d.min()))
        return pos


def iter_prims(prim):
    yield prim
    for c in prim.GetAllChildren():
        yield from iter_prims(c)
