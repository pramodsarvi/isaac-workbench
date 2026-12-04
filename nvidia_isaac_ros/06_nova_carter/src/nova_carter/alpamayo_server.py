"""Alpamayo 2 Edge (NVIDIA, zero-shot, no fine-tuning) policy server for "go to the {colour} box": same /reset, /act
protocol and port as policy_server.py, so scripts/vla_run.py / vla_evaluate.py use it unchanged (--policy vla).
Run in its own venv (torch 2.8 / transformers 5.17 pins clash with the Isaac and LeRobot envs): tools/setup_alpamayo.sh.
UNRUN on a GPU: needs a CUDA GPU with BF16 (NVIDIA validates H100 only), x86_64 Linux. Weights are NON-COMMERCIAL.

  $ALPAMAYO_VENV/bin/python src/nova_carter/alpamayo_server.py --model $EDGE_ROBOTICS_MODEL [--port 8772] [--device cuda]
"""
import argparse
import os
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--model", default=os.environ.get("EDGE_ROBOTICS_MODEL"), help="local snapshot dir of nvidia/Alpamayo2-Edge-Robotics")
parser.add_argument("--port", type=int, default=8772)
parser.add_argument("--device", default="cuda")
parser.add_argument("--attn", default=None, help="sdpa on non-Hopper GPUs if flash-attn is unavailable")
args = parser.parse_args()
if not args.model:
    raise SystemExit("--model or EDGE_ROBOTICS_MODEL is required (see tools/setup_alpamayo.sh)")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from nova_carter import policy_http  # noqa: E402
from nova_carter.alpamayo import AlpamayoAdapter  # noqa: E402
from alpamayo2_edge_robotics.policy import WaypointPolicy  # noqa: E402
from alpamayo2_edge_robotics.prompt import history_frame_indices  # noqa: E402

kw = {"device": args.device} | ({"attn_implementation": args.attn} if args.attn else {})
adapter = AlpamayoAdapter(WaypointPolicy(args.model, **kw).predict, history=history_frame_indices)
server = policy_http.make_server(adapter.act, adapter.reset, "127.0.0.1", args.port)
print(f"alpamayo server on 127.0.0.1:{args.port} ({args.model}, {args.device})", flush=True)
server.serve_forever()
