"""Look for an official Microduck asset in the configured Isaac asset root (run on the GPU box).
    python scripts/find_isaac_asset.py      # prints matches; exit 0 if one is found, 1 if not
Uses isaacsim.storage.native as the IsaacSim skill `isaac-sim-assets` prescribes (no hard-coded endpoints)."""
import sys
from isaacsim import SimulationApp
app = SimulationApp({"headless": True})
from isaacsim.storage.native import get_assets_root_path, path_join
import omni.client

root = get_assets_root_path()
print("asset root:", root)
hits = []
def walk(url, depth):
    if depth > 3: return
    res, entries = omni.client.list(url)
    if res != omni.client.Result.OK: return
    for e in entries:
        u = path_join(url, e.relative_path)
        if any(k in e.relative_path.lower() for k in ("microduck", "micro_duck", "pollen", "duck")): hits.append(u)
        if e.flags & omni.client.ItemFlags.CAN_HAVE_CHILDREN: walk(u, depth + 1)
if root: walk(path_join(root, "Isaac/Robots"), 0)
print("matches:", *hits, sep="\n  ") if hits else print("no Microduck in the Isaac asset library; keep the MJCF import")
app.close(); sys.exit(0 if hits else 1)
