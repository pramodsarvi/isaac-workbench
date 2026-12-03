"""Desk/lab sorter on the Waveshare RoArm-M2-S.

The robot side (kinematics, object catalog, scripted expert, Isaac Sim env, policy servers) lives in
../02_roarm_m2s_pick/src/roarm and is imported, not copied. `desk_sorter.paths` puts it on sys.path.
"""
from desk_sorter import paths  # noqa: F401  (side effect: 02's src on sys.path)
