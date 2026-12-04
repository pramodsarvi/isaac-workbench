"""Evaluate language-commanded walking: success rate with Wilson 95% CI, safety-intervention statistics, scripted baseline.
Seeds 1000..1000+N-1 (never used for training), one marker layout + colour + phrasing per seed, 30 s limit.

  python scripts/evaluate_vla.py --policy expert --name expert_mock                    # CPU mock backend (plumbing check)
  python scripts/evaluate_vla.py --policy expert --backend isaac --headless            # scripted baseline, real RL policy (UNRUN)
  python scripts/evaluate_vla.py --policy vla --backend isaac --headless --name smolvla_go2_4k   # needs policy_server.py (UNRUN)
  add --heldout-phrasing for the unseen-wording split. Writes logs/eval_vla_<name>.json.
The governor is always on; the report counts how often it acted (flags) and how many episodes it aborted."""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from go2_locomotion.vla.factory import base_parser, make_actor, make_env, start_isaac_if_needed  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--policy", choices=["expert", "vla"], default="vla")
p.add_argument("--server", default="http://127.0.0.1:8770")
p.add_argument("--name", default=None)
p.add_argument("--episodes", type=int, default=100)
p.add_argument("--first-seed", type=int, default=1000)
p.add_argument("--heldout-phrasing", action="store_true")
a, app = start_isaac_if_needed(p)

from go2_locomotion.vla import contract as C  # noqa: E402
from go2_locomotion.vla.runner import run_episode, summarize  # noqa: E402
from go2_locomotion.vla.safety import Governor  # noqa: E402

if a.first_seed < C.TRAIN_SEED_LIMIT:
    sys.exit(f"evaluation seeds must be >= {C.TRAIN_SEED_LIMIT}")
name = a.name or f"{a.policy}_{a.backend}"
env, actor, gov, rows = make_env(a, a.heldout_phrasing), make_actor(a.policy, a.server), Governor(), []
for k in range(a.episodes):
    r = run_episode(env, actor, gov, C, a.first_seed + k)
    rows.append(r)
    n = sum(x["success"] for x in rows)
    print(f"[eval] {name} seed {r['seed']} {str(r['target']):5s} {r['reason']:13s} steps {r['steps']:3d} gov-steps {r['safety_steps']:3d}  "
          f"running {n}/{len(rows)}", flush=True)
s = summarize(rows, name, a.policy, {"backend": a.backend, "heldout_phrasing": a.heldout_phrasing,
                                     "policy_server_errors": getattr(actor, "errors", 0)})
os.makedirs(os.path.join(ROOT, "logs"), exist_ok=True)
with open(os.path.join(ROOT, "logs", f"eval_vla_{name}.json"), "w") as f:
    json.dump(s, f, indent=1, default=float)
print(f"[eval] FINAL {name} ({a.backend}): {s['successes']}/{s['episodes']} = {s['success_rate']:.0%} "
      f"(95% CI {s['ci95'][0]:.0%}-{s['ci95'][1]:.0%}); governor aborted {s['safety']['aborted_episodes']} episodes, "
      f"acted in {s['safety']['episodes_with_intervention']}; flags {s['safety']['flag_counts']}")
if app is not None:
    app.close()
