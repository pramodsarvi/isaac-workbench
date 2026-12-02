"""Shim: PPO lives in nvidia_isaac_ros/common/locorl (shared by the locomotion projects)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), *[".."] * 3, "common"))
from locorl.ppo import *  # noqa
