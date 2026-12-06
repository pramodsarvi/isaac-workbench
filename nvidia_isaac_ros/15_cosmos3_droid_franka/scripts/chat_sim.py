"""Type a task in the terminal; the Qwen2.5-VL planner + multi-step task loop runs it (CPU fake sim, no Isaac Sim).

  python scripts/chat_sim.py                       # scripted stand-in policy in-process, FakeVLM (CPU, no models)
  python scripts/chat_sim.py --url http://127.0.0.1:8774    # policy over HTTP (src/.../server.py, e.g. --backend cosmos)
  python scripts/chat_sim.py --vlm qwen            # real Qwen2.5-VL planner/checker (UNRUN; needs GPU + .venv-models)
  python scripts/chat_sim.py --backend isaac       # not built (stage 3)

Also from another shell:  echo "pick up the red cube" > logs/chat.fifo
Commands: any instruction | reset | stop | help | quit.  FakeVLM reads the sim state, so it tests plumbing, not perception.
"""
import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from cosmos3_droid_franka import contract as C  # noqa: E402
from cosmos3_droid_franka.chat import HELP, Inbox, Session  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--backend", choices=["fake", "isaac"], default="fake")
p.add_argument("--url", default=None, help="policy server; default = in-process scripted stand-in")
p.add_argument("--vlm", choices=["fake", "qwen"], default="fake")
p.add_argument("--seed", type=int, default=C.EVAL_SEED_MIN)
a, _ = p.parse_known_args()
if a.backend == "isaac":
    raise SystemExit("stage 3 (Isaac Sim scene) is not built; see HANDOFF.md. Use --backend fake.")

inbox = Inbox(os.path.join(ROOT, "logs", "chat.fifo"))
if a.url:
    from cosmos3_droid_franka.http import PolicyClient
    cl = PolicyClient(a.url)
    act, reset = cl.act, cl.reset
else:
    from cosmos3_droid_franka.rollout import scripted_predict
    act, reset = scripted_predict, (lambda: None)
holder = []
if a.vlm == "qwen":
    from cosmos3_droid_franka.vlm import QwenVLM
    vlm = QwenVLM()
else:
    from cosmos3_droid_franka.vlm import FakeVLM
    vlm = FakeVLM(lambda: holder[0].env if holder else None)


def say(m):
    print(f"[chat] {m}", flush=True)


s = Session(act, vlm, seed=a.seed, reset=reset, say=say)
holder.append(s)
say(f"ready ({a.backend}, vlm={a.vlm}). cubes: {', '.join(sorted(s.env.cubes))}. {HELP}")
while True:
    if any(s.handle(line) == "quit" for line in inbox.drain()):
        break
    if not s.tick():
        time.sleep(0.05)       # idle: an Isaac backend would step the sim here
