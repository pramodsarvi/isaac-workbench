"""Project paths, plus 07_so101_vla/src on sys.path so `import so101_vla` (SO-101 IK + scripted expert) works.

Reuse, not copy: the LeKiwi arm is an SO-101 follower, so 07's URDF-based kinematics apply to it unchanged (the
mount transform from the LeKiwi body to the SO-101 base_link lives in config/app.yaml, robot.arm_mount).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, "config")
LOGS = os.path.join(ROOT, "logs")
RUNS = os.path.join(LOGS, "runs")
REPORTS = os.path.join(LOGS, "reports")
SO101_SRC = os.path.normpath(os.path.join(ROOT, "..", "07_so101_vla", "src"))

if SO101_SRC not in sys.path:
    sys.path.insert(0, SO101_SRC)


def load_yaml(name_or_path):
    import yaml

    p = name_or_path if os.path.isabs(name_or_path) else os.path.join(CONFIG, name_or_path)
    with open(p) as f:
        return yaml.safe_load(f)
