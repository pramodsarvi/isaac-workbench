"""Bridge server on :8774 exposing http.py's /reset, /act. `--backend scripted` (CPU stand-in) or `--backend cosmos` (needs
cosmos_backend.py, unwritten, and a running Cosmos policy server on a GPU box)."""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cosmos3_droid_franka import http  # noqa: E402
from cosmos3_droid_franka.adapter import CosmosAdapter  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--backend", choices=("scripted", "cosmos"), default="scripted")
p.add_argument("--cosmos-url", default="ws://localhost:8000")
p.add_argument("--port", type=int, default=8774)
a = p.parse_args()
if a.backend == "cosmos":
    from cosmos3_droid_franka.cosmos_backend import make_predict
    predict = make_predict(a.cosmos_url)
else:
    from cosmos3_droid_franka.rollout import scripted_predict as predict
adapter = CosmosAdapter(predict)
srv = http.make_server(adapter.act, adapter.reset, "127.0.0.1", a.port)
print(f"bridge on 127.0.0.1:{a.port} backend={a.backend}", flush=True)
srv.serve_forever()
