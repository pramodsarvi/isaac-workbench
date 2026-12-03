"""Project paths, and 02_roarm_m2s_pick/src on sys.path so `import roarm` works (reuse, no copy)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CONFIG = os.path.join(ROOT, "config")
LOGS = os.path.join(ROOT, "logs")
RUNS = os.path.join(LOGS, "runs")
ROARM02 = os.path.normpath(os.path.join(ROOT, "..", "02_roarm_m2s_pick"))
ROARM02_SRC = os.path.join(ROARM02, "src")

if ROARM02_SRC not in sys.path:
    sys.path.insert(0, ROARM02_SRC)
