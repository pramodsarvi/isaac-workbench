"""Isaac Sim body for the VLA env: one Crazyflie from IsaacSwarm, driven by an external velocity setpoint through the EXISTING
CascadedPID + mixer at 500 Hz. NOT RUN (written without Isaac Sim). Needs a running SimulationApp BEFORE this is imported.

VLA step (10 Hz) = 50 physics steps. The command (already governed) is held; yaw_rate is integrated into the controller's
yaw setpoint. Reset teleports the drone to a hover start (START_Z) via RigidPrim.set_world_poses - the takeoff is NOT flown.
Arena frame == Isaac world frame. Markers, no-fly boxes and the room are virtual (only in the observation image and the
governor); no walls exist in the scene, so "out_of_bounds" is judged geometrically. Battery is the linear model of the Phase D
mock (FLIGHT_TIME_S), not a simulated pack."""
import numpy as np

from . import contract as C
from .env import CfVlaEnv


class ExternalMission:
    """Stands in for SwarmMission: returns ('vel', v, yaw) from the last command."""
    def __init__(self):
        self.v, self.yaw_rate, self.yaw = np.zeros(3), 0.0, 0.0

    def setpoints(self, pos, t, dt):
        self.yaw += self.yaw_rate * dt
        return [("vel", self.v.copy(), self.yaw)]


class IsaacCfEnv(CfVlaEnv):
    def __init__(self, fence=None, usd_path=None, hz=500, **kw):
        super().__init__(fence=fence, **kw)
        from isaacsim.core.api import World
        from crazyflie_swarm.sim_env import IsaacSwarm
        self.hz = hz
        self.world = World(stage_units_in_meters=1.0, physics_dt=1.0 / hz, rendering_dt=1.0 / 50)
        self.world.scene.add_default_ground_plane()
        self.swarm = IsaacSwarm(self.world, 1, "hover", usd_path=usd_path, physics_hz=hz)
        self.mission = ExternalMission()
        self.swarm.mission = self.mission
        self.world.reset()
        self.world.add_physics_callback("cf_vla_ctrl", lambda dt: self.swarm.on_physics_step(dt))
        self.sub = int(round(self.dt * hz))

    def _read(self):
        pos, quat = self.swarm.view.get_world_poses()
        lin = self.swarm.view.get_linear_velocities()
        f = lambda x: np.asarray(x.cpu() if hasattr(x, "cpu") else x, float).reshape(-1, x.shape[-1])[0]
        return f(pos), f(quat), f(lin)

    def _reset_body(self, rng):
        x0, x1, y0, y1 = self.fence.bounds
        start = np.array([rng.uniform(x0 + 1.0, x0 + 1.8), rng.uniform(y0 + 0.8, y1 - 0.8), C.START_Z])
        yaw = float(rng.uniform(-np.pi, np.pi))
        q = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])
        v = self.swarm.view
        v.set_world_poses(positions=start[None], orientations=q[None])
        v.set_linear_velocities(np.zeros((1, 3))); v.set_angular_velocities(np.zeros((1, 3)))
        for c in self.swarm.ctrls:
            c.reset()
        self.mission.v[:] = 0.0; self.mission.yaw_rate = 0.0; self.mission.yaw = yaw
        self.swarm.t = 0.0
        self.world.step(render=False)

    def _advance(self, cmd):
        self.mission.v[:] = cmd[:3]
        self.mission.yaw_rate = float(cmd[3])
        for _ in range(self.sub):
            self.world.step(render=False)

    def _pose(self):
        p, q, _ = self._read()
        w, x, y, z = q
        return p, float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))

    def _vel(self):
        return tuple(self._read()[2])

    def _tilt(self):
        from crazyflie_swarm.dynamics import quat_to_rot
        return float(np.degrees(np.arccos(np.clip(quat_to_rot(self._read()[1])[2, 2], -1, 1))))
