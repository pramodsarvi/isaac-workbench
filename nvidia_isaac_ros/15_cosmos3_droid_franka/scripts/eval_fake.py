"""Run seeded eval episodes in the CPU fake sim through the bridge: python scripts/eval_fake.py [--url http://127.0.0.1:8774] [-n 20]"""
import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from cosmos3_droid_franka import contract as C  # noqa: E402
from cosmos3_droid_franka.http import PolicyClient  # noqa: E402
from cosmos3_droid_franka.rollout import run_episode  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://127.0.0.1:8774")
p.add_argument("-n", type=int, default=20)
a = p.parse_args()
cl = PolicyClient(a.url)
res = [run_episode(cl.act, C.EVAL_SEED_MIN + i, cl.reset) for i in range(a.n)]
print(Counter(r["status"] for r in res), "mean queries", sum(r["queries"] for r in res) / len(res))
