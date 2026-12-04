"""Shared command lines for collect / evaluate. Per-project scripts are 5 lines: build the spec and call run().
--backend kin (CPU mock, no Isaac) or lab (Isaac Lab; make_lab_env(args, spec) supplied by the project's vla.py)."""
import argparse
import os
from . import rollout as R
from .http import HttpPolicy
from .kinsim import KinSim


def _parser(mode, spec):
    p = argparse.ArgumentParser(description=f"{spec.name}: {mode}")
    p.add_argument("--backend", choices=["kin", "lab"], default="lab")
    p.add_argument("--episodes", type=int, default=300 if mode == "collect" else 100)  # drive ignores it
    p.add_argument("--out", default=None)
    if mode == "collect":
        p.add_argument("--first-seed", type=int, default=0)
        p.add_argument("--noise", type=float, default=0.3, help="executed-command noise (labels stay clean)")
    elif mode == "evaluate":
        p.add_argument("--policy", choices=["scripted", "zero", "server"], default="server")
        p.add_argument("--name", default=None)
        p.add_argument("--first-seed", type=int, default=1000)
        p.add_argument("--split", choices=["train", "heldout"], default="train", help="heldout = unseen phrasings")
        p.add_argument("--server", default="http://127.0.0.1:8771")
    if mode == "drive":
        p.add_argument("--instruction", required=True, help='e.g. "go to the red ball"')
        p.add_argument("--policy", choices=["scripted", "vla"], default="vla", help="vla = SmolVLA behind the policy server")
        p.add_argument("--server", default="http://127.0.0.1:8771")
        p.add_argument("--seed", type=int, default=1000)
    p.add_argument("--rl-policy", default=None, help="RL walking policy .pt (lab backend)")
    return p


def run(mode, spec, root, make_lab_env=None, argv=None):
    p = _parser(mode, spec)
    args, _ = p.parse_known_args(argv)
    app = None
    if args.backend == "lab":
        from isaaclab.app import AppLauncher                 # Isaac Lab must start before any other omni/isaaclab import
        AppLauncher.add_app_launcher_args(p)
        args = p.parse_args(argv)
        args.enable_cameras = True                           # the VLA camera needs rendering even when headless
        app = AppLauncher(args).app
        env = make_lab_env(args, spec)
    else:
        args = p.parse_args(argv)
        env = KinSim(spec)
    try:
        if mode == "drive":
            from . import expert as X
            sc = X.sample_scenario(args.seed, spec, text=args.instruction)
            ctrl = R.ScriptedBaseline(spec) if args.policy == "scripted" else HttpPolicy(args.server)
            ok, info, _, _ = R.run_episode(env, spec, sc, ctrl)
            print(f"[drive] {sc.instruction!r} ({args.policy}): {'SUCCESS' if ok else 'fail'} {info}")
        elif mode == "collect":
            out = args.out or os.path.join(root, "data/vla_raw/run0")
            res = R.collect(env, spec, out, args.episodes, args.first_seed, args.noise)
            print(f"[collect] done {res} -> {out}")
        else:
            ctrl = {"scripted": lambda: R.ScriptedBaseline(spec), "zero": R.ZeroBaseline,
                    "server": lambda: HttpPolicy(args.server)}[args.policy]()
            name = args.name or f"{args.policy}_{args.backend}_{args.split}"
            R.evaluate(env, spec, ctrl, name, args.episodes, args.first_seed, args.split,
                       out_json=os.path.join(root, "logs", f"vla_eval_{name}.json"))
    finally:
        if app is not None:
            app.close()
