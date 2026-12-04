"""Record scripted-expert demonstrations for the language-commanded Go2 (resumable; training seeds < 1000).

  python scripts/collect_vla_demos.py --episodes 300 --seed 0 --out data/raw/run0                      # CPU mock backend
  python scripts/collect_vla_demos.py --backend isaac --headless --episodes 300 --out data/raw/run0    # GPU box (UNRUN)
Re-running the same command continues: attempt k uses seed (--seed + k); progress.json + the ep_*.npz files are the state.
Only successful episodes without a safety abort are kept. tools/to_lerobot.py converts them."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from go2_locomotion.vla.factory import base_parser, make_actor, make_env, start_isaac_if_needed  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--episodes", type=int, default=100, help="successful episodes to keep in total (incl. earlier runs)")
p.add_argument("--seed", type=int, default=0, help="first attempt seed; use a different range for each --out dir")
p.add_argument("--out", default="data/raw/run0")
a, app = start_isaac_if_needed(p)

from go2_locomotion.vla import contract as C  # noqa: E402
from go2_locomotion.vla.runner import collect  # noqa: E402
from go2_locomotion.vla.safety import Governor  # noqa: E402

pr = collect(make_env(a), make_actor("expert"), Governor(), C, os.path.join(ROOT, a.out), a.episodes, a.seed)
print(f"[collect] done: kept {pr['kept']} of {pr['tried']} attempts -> {a.out} (backend {a.backend})")
if app is not None:
    app.close()
