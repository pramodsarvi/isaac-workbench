"""Harder, more varied terrain for the official Isaac Lab MicroDuck rough task (blind policy).

Same robot, rewards and curriculum as `IsaacContrib-Velocity-Rough-MicroDuck`; only the terrain generator changes:
taller stairs up AND down, steeper slopes both ways, random-grid blocks, uniform bumps, waves. Rows are difficulty."""
import isaaclab.terrains as T
from isaaclab.utils.configclass import configclass
from isaaclab_tasks.contrib.microduck.rough_env_cfg import MicroDuckVelocityRoughEnvCfg

HF = dict(vertical_scale=0.001, horizontal_scale=0.05)


@configclass
class MicroDuckVelocityRoughHardEnvCfg(MicroDuckVelocityRoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        g = self.scene.terrain.terrain_generator
        g.sub_terrains = {
            "flat": T.MeshPlaneTerrainCfg(proportion=0.10),
            "stairs_up": T.MeshPyramidStairsTerrainCfg(proportion=0.15, step_height_range=(0.0, 0.04), step_width=0.15,
                                                       platform_width=2.0, border_width=1.0),
            "stairs_down": T.MeshInvertedPyramidStairsTerrainCfg(proportion=0.15, step_height_range=(0.0, 0.04),
                                                                 step_width=0.15, platform_width=2.0, border_width=1.0),
            "random_grid": T.MeshRandomGridTerrainCfg(proportion=0.15, grid_width=0.35, grid_height_range=(0.0, 0.03),
                                                      platform_width=1.5),
            "slope_up": T.HfPyramidSlopedTerrainCfg(proportion=0.10, slope_range=(0.03, 0.30), platform_width=2.0, **HF),
            "slope_down": T.HfInvertedPyramidSlopedTerrainCfg(proportion=0.10, slope_range=(0.03, 0.30),
                                                              platform_width=2.0, **HF),
            "bumps": T.HfRandomUniformTerrainCfg(proportion=0.15, noise_range=(0.0, 0.03), noise_step=0.002,
                                                 downsampled_scale=0.2, **HF),
            "waves": T.HfWaveTerrainCfg(proportion=0.10, amplitude_range=(0.0, 0.04), num_waves=4, **HF),
        }
