"""Fetch Microduck's MJCF + meshes from Pollen's repo at the pinned commit into assets/mjcf/ (git-ignored).
    python scripts/fetch_model.py            # any python 3, needs git + network
Meshes are CC BY-NC-SA 4.0 (non-commercial, attribution, share-alike): they stay out of this repo; see assets/mjcf/NOTICE.md."""
import os, shutil, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from microduck.model import UPSTREAM, COMMIT, MJCF_SUBDIR, WALK_XML

cache = os.path.expanduser(os.environ.get("MICRODUCK_SRC", "~/.cache/microduck_rl"))
run = lambda *c, **k: subprocess.run(c, check=True, **k)
if not os.path.isdir(os.path.join(cache, ".git")):
    run("git", "clone", "--filter=blob:none", "--no-checkout", UPSTREAM, cache)
run("git", "-C", cache, "fetch", "-q", "--depth", "1", "origin", COMMIT)
run("git", "-C", cache, "checkout", "-q", "--force", COMMIT)

src, out = os.path.join(cache, MJCF_SUBDIR), os.path.join(ROOT, "assets/mjcf")
shutil.rmtree(out, ignore_errors=True); os.makedirs(out)
for f in os.listdir(src):                       # robot/scene xmls + includes; skip .part metadata
    if f.endswith(".xml"): shutil.copy2(os.path.join(src, f), out)
shutil.copytree(os.path.join(src, "assets"), os.path.join(out, "assets"), ignore=shutil.ignore_patterns("*.part"))
for lic in ("LICENSE", "LICENSE-MODELS.md"): shutil.copy2(os.path.join(cache, lic), os.path.join(out, lic))
open(os.path.join(out, "NOTICE.md"), "w").write(
    f"# Microduck model files\n\nFrom {UPSTREAM} at commit {COMMIT} by Pollen Robotics.\n"
    "MJCF (.xml): Apache-2.0 (LICENSE). Meshes (assets/*.stl): CC BY-NC-SA 4.0 (LICENSE-MODELS.md), "
    "https://creativecommons.org/licenses/by-nc-sa/4.0/ . Unmodified copies; converted USD is an adaptation under the same license.\n")
assert os.path.exists(os.path.join(out, WALK_XML)), "robot_walk.xml missing upstream: check MJCF_SUBDIR / COMMIT"
n = len([f for f in os.listdir(os.path.join(out, "assets")) if f.endswith(".stl")])
print(f"fetched {WALK_XML} + {n} meshes -> {out}")
