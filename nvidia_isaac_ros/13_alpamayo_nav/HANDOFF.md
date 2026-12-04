# HANDOFF: alpamayo_nav

State on 2026-12-05. Read `HISTORY.md` (decisions, timeline) and `README.md` too. Update this before you stop.

## Where it stands
| Stage | Status | Evidence |
|---|---|---|
| 1. Adapter + server + CPU smoke | done | `python -m pytest tests` 6/6 (Mac) |
| 2. Real model on GPU | not run | |
| 3. Isaac Sim scene | not started | |

## Run it
```bash
python -m pytest tests                                   # CPU
tools/setup_alpamayo.sh                                  # GPU box; add the printed exports
$ALPAMAYO_VENV/bin/python src/alpamayo_nav/server.py     # port 8773
```

## Next steps, in order
1. GPU box: `tools/setup_alpamayo.sh`, start the server, POST one /act with a real image; record latency per call.
2. If flash-attn fails on a non-Hopper GPU: `--attn sdpa`.
3. Build the Isaac Sim arena in `scripts/run_sim.py` (mirror `fake_sim.py`), drive it with `http.PolicyClient`.

## Gotchas (do not re-learn)
- Weights are NON-COMMERCIAL.
- The loader takes a local dir, not a HF id; the revision is pinned at download time only.
- Fake sim draws every obstacle on purpose: hidden obstacles make camera-only tests meaningless.
