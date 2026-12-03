"""Train MicroDuck on the harder terrain: registers the task, then runs Isaac Lab's train CLI.
  cd ~/IsaacLab && uv run --extra isaacsim --extra rsl-rl python <this file> --rl_library rsl_rl --task Workbench-Velocity-RoughHard-MicroDuck ..."""
import os, sys
import warp as wp
wp.config.enable_backward = False
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import gymnasium as gym
gym.register(id="Workbench-Velocity-RoughHard-MicroDuck", entry_point="isaaclab.envs:ManagerBasedRLEnv",
             disable_env_checker=True, kwargs={
    "env_cfg_entry_point": "microduck.rough_hard:MicroDuckVelocityRoughHardEnvCfg",
    "rsl_rl_cfg_entry_point": "isaaclab_tasks.contrib.microduck.agents.rsl_rl_ppo_cfg:MicroDuckRoughSymmetricPPORunnerCfg",
    "rsl_rl_with_symmetry_cfg_entry_point": "isaaclab_tasks.contrib.microduck.agents.rsl_rl_ppo_cfg:MicroDuckRoughSymmetricPPORunnerCfg"})
from isaaclab_rl.entrypoints import run_train_cli
if __name__ == "__main__":
    raise SystemExit(run_train_cli())
