"""Procedural terrain + curriculum for the locomotion envs (Isaac Lab terrain generator).

Small robots, small terrain: heights are in centimetres. Robots start on easy rows; at reset an env moves to a harder
row when it covered at least half the distance its command asked for, and to an easier one when it covered less
than a quarter. Policies are blind (no height scan): proprioception only, so terrain stays mild.
Call make_terrain() only after AppLauncher started the app (isaaclab imports)."""
from dataclasses import dataclass
import torch


@dataclass
class TerrainSpec:
    flat: float = 0.25            # proportions (normalised by the generator)
    rough: float = 0.3
    slope_up: float = 0.15
    slope_down: float = 0.15
    stairs: float = 0.15
    rough_max: float = 0.01       # m, random-uniform height noise at the hardest level
    slope_max: float = 0.15       # rise/run (0.15 ~ 8.5 deg)
    step_max: float = 0.02        # m, stair height at the hardest level
    step_width: float = 0.15      # m
    tile: float = 4.0             # m, square tile
    rows: int = 10                # difficulty levels
    cols: int = 10                # variety per level
    max_init_level: int = 2


def make_terrain(spec: TerrainSpec | None, friction=1.0):
    import isaaclab.sim as sim_utils
    import isaaclab.terrains as tg
    from isaaclab.terrains import TerrainGeneratorCfg, TerrainImporterCfg
    mat = sim_utils.RigidBodyMaterialCfg(friction_combine_mode="multiply", restitution_combine_mode="multiply",
                                         static_friction=friction, dynamic_friction=friction)
    if spec is None:
        return TerrainImporterCfg(prim_path="/World/ground", terrain_type="plane", collision_group=-1,
                                  physics_material=mat, debug_vis=False)
    s = spec; sub = {}
    # Isaac Lab v3: height-field sub-terrains default to 0.1 m / 5 mm and only inherit the generator's scales when None,
    # so set them explicitly (a 2 mm noise step would round to zero -> ZeroDivisionError).
    HF = dict(horizontal_scale=0.05, vertical_scale=0.001)
    if s.flat: sub["flat"] = tg.MeshPlaneTerrainCfg(proportion=s.flat)
    if s.rough: sub["rough"] = tg.HfRandomUniformTerrainCfg(proportion=s.rough, noise_range=(0.0, s.rough_max),
                                                           noise_step=0.002, border_width=0.25, **HF)
    if s.slope_up: sub["slope_up"] = tg.HfPyramidSlopedTerrainCfg(proportion=s.slope_up, slope_range=(0.0, s.slope_max),
                                                                 platform_width=1.0, border_width=0.25, **HF)
    if s.slope_down: sub["slope_down"] = tg.HfInvertedPyramidSlopedTerrainCfg(
        proportion=s.slope_down, slope_range=(0.0, s.slope_max), platform_width=1.0, border_width=0.25, **HF)
    if s.stairs: sub["stairs"] = tg.MeshPyramidStairsTerrainCfg(
        proportion=s.stairs, step_height_range=(0.25 * s.step_max, s.step_max), step_width=s.step_width,
        platform_width=1.0, border_width=0.5)
    gen = TerrainGeneratorCfg(size=(s.tile, s.tile), border_width=10.0, num_rows=s.rows, num_cols=s.cols,
                              horizontal_scale=0.05, vertical_scale=0.001, slope_threshold=0.75,
                              use_cache=False, curriculum=True, sub_terrains=sub)
    return TerrainImporterCfg(prim_path="/World/ground", terrain_type="generator", terrain_generator=gen,
                              max_init_terrain_level=s.max_init_level, collision_group=-1,
                              physics_material=mat, debug_vis=False)


def curriculum_moves(dist, cmd_speed, episode_s, tile):
    """Pure torch (CPU-testable). dist: metres travelled from the tile origin; cmd_speed: |commanded planar speed|.
    Returns (move_up, move_down) bool tensors. Stand-still commands never move."""
    expected = (cmd_speed * episode_s).clamp(max=tile / 2)
    moving = cmd_speed > 0.05
    up = moving & (dist > 0.5 * expected)
    down = moving & (dist < 0.25 * expected) & ~up
    return up, down


def curriculum_moves_path(path, cmd_speed, elapsed_s, survived, fell):
    """Path-length curriculum (pure torch, CPU-testable). Replaces curriculum_moves for commands with yaw: a robot that
    turns drives in circles, so its distance from the start stays small even when it tracks perfectly.
    path: metres of planar path walked this episode; cmd_speed: |commanded forward speed|; elapsed_s: episode time so far;
    survived: reached the time limit; fell: terminated early.
    up   = survived and (not commanded to move, or walked at least half of the commanded path)
    down = fell, or commanded to move and walked under a quarter of it."""
    expected = cmd_speed * elapsed_s
    moving = cmd_speed > 0.05
    ok = ~moving | (path > 0.5 * expected)
    up = survived & ok & ~fell
    down = fell | (moving & (path < 0.25 * expected) & ~up)
    return up, down
