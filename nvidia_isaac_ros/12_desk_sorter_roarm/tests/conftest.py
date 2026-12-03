"""CPU tests (Mac OK): numpy, scipy, pyyaml, usd-core (02's expert imports pxr via roarm.scene). No Isaac, no GPU."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "eval"))
import desk_sorter  # noqa: E402,F401  (puts 02's src on sys.path)
