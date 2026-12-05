# HANDOFF: alpamayo_nav

## UPDATE 2026-12-05 (GPU box: RTX 6000 Ada 48 GB, shared; Ubuntu 22.04, ROS 2 Humble sourced in the login shell)
- **CPU tests 6/6 pass here** (183 s). Integration smoke re-measured standalone: **19/20 success, 1 wrong_box** on eval seeds
  `EVAL_SEED_MIN..+19` (248 s), identical to the Mac. Fake model only: plumbing and control, not navigation quality.
- How to run the tests on this box (pytest is not in env_isaacsim, and ROS Humble's pytest plugins on PYTHONPATH break collection):
  `python -m venv --system-site-packages <dir>` with env_isaacsim's python, `<dir>/bin/pip install pytest`, then
  `PYTHONPATH= <dir>/bin/python -m pytest -p no:launch_testing -p no:launch_ros tests`.
- **Fixed `run.sh`**: sourced `../env.sh` (wrong since the move to `nvidia_isaac_ros/NN_*`; now `../../env.sh`) and gated vglrun
  on `/dev/dri/renderD128` (this box has renderD135; now any `renderD*`). `scripts/run_sim.py` itself was not run (it is an empty template).
- **Real weights: checked, NOT downloaded.** `nvidia/Alpamayo2-Edge-Robotics` @ `633166207f038c0f2f986b98bb2237e081f07c0d` is
  public and **not gated** (HF API `gated: false`, `config.json` resolves without a token), 9 files, **5.29 GB**
  (`model-00001-of-00002.safetensors` 4.26 GB + `-00002` 1.01 GB + tokenizer 17 MB). Over the 5 GB cap of this session, so stage 2
  is blocked on a user OK only. The code repo (`NVlabs/alpamayo2-edge-robotics`) is reachable; `uv` is at `/root/.local/bin/uv`;
  `../../.work` does not exist yet. Weights licence is NVIDIA non-commercial (README).
- **To unblock stage 2** (≈5.3 GB weights + a torch 2.8 venv; flash-attn should build for Ada sm_89, else `--attn sdpa`):
  ```bash
  cd /root/isaac-workbench/nvidia_isaac_ros/13_alpamayo_nav
  tools/setup_alpamayo.sh            # clones code + uv venv + pinned snapshot into /root/isaac-workbench/.work; prints exports
  export ALPAMAYO_VENV=/root/isaac-workbench/.work/alpamayo2-edge-robotics/.venv
  export EDGE_ROBOTICS_MODEL=/root/isaac-workbench/.work/Alpamayo2-Edge-Robotics
  nvidia-smi                          # need free memory first: the GPU is shared
  $ALPAMAYO_VENV/bin/python src/alpamayo_nav/server.py --model $EDGE_ROBOTICS_MODEL   # port 8773; POST /act, time it
  ```
- Next: the above, then record /act latency; then stage 3 (Isaac arena in `scripts/run_sim.py`).

---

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
