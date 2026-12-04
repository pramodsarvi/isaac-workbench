"""Command the Go2 with one sentence. --policy vla asks the SmolVLA server for (vx, vy, wz); --policy expert uses the scripted
expert. Either way the command goes through the safety governor before the walking policy.

  python scripts/run_vla.py --policy expert --task "walk to the red marker"                 # CPU mock backend
  python scripts/run_vla.py --policy vla --backend isaac --task "go to the blue marker"     # GPU box + policy server (UNRUN)
The marker layout is drawn from --seed; the colour in --task decides the target (default: the seed's own task)."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(ROOT, "src"), os.path.join(ROOT, "..", "common")]
from go2_locomotion.vla.factory import base_parser, make_actor, make_env, start_isaac_if_needed  # noqa: E402

p = base_parser(__doc__)
p.add_argument("--policy", choices=["expert", "vla"], default="vla")
p.add_argument("--server", default="http://127.0.0.1:8770")
p.add_argument("--task", default=None)
p.add_argument("--seed", type=int, default=2000)
a, app = start_isaac_if_needed(p)

from go2_locomotion.vla import contract as C  # noqa: E402
from go2_locomotion.vla.runner import run_episode  # noqa: E402
from go2_locomotion.vla.safety import Governor  # noqa: E402

env = make_env(a)
if a.task:
    col = C.parse_colour(a.task)
    if col is None:
        sys.exit(f"no known colour in {a.task!r}; colours: {', '.join(C.COLOURS)}")
    _reset = env.reset

    def reset(seed=None):
        _reset(seed)
        env.target, env.task = col, a.task
        return a.task
    env.reset = reset
r = run_episode(env, make_actor(a.policy, a.server), Governor(), C, a.seed)
print(f"task {r['task']!r}: {r['reason']} after {r['steps']} steps ({r['steps'] * env.dt:.1f} s); governor acted in "
      f"{r['safety_steps']} steps {r['flags']}")
if app is not None:
    app.close()
