"""Shared CLI plumbing for scripts/{collect_vla_demos,evaluate_vla,run_vla}.py. Isaac is imported only for --backend isaac."""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def base_parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--backend", choices=["mock", "isaac"], default="mock",
                   help="mock = CPU kinematic stand-in (plumbing + safety only); isaac = RL policy in Isaac Lab (needs a GPU box)")
    p.add_argument("--rl-policy", default=os.path.join(ROOT, "policies/policy.pt"), help="frozen walking policy (isaac backend)")
    p.add_argument("--headless", action="store_true")
    return p


def start_isaac_if_needed(p):
    """Returns (args, app_or_None). For --backend isaac the AppLauncher flags are added and the app is started first."""
    pre, _ = p.parse_known_args()
    if pre.backend != "isaac":
        return p.parse_args(), None
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(p)
    if not any("--headless" in x.option_strings for x in p._actions):
        p.add_argument("--headless", action="store_true")
    a = p.parse_args()
    return a, AppLauncher(a).app


def make_env(a, heldout_phrasing=False):
    if a.backend == "mock":
        from .env import MockGo2Env
        return MockGo2Env(heldout_phrasing=heldout_phrasing)
    from .isaac_env import IsaacGo2Env
    return IsaacGo2Env(a.rl_policy, heldout_phrasing=heldout_phrasing)


def make_actor(kind, server=None, **kw):
    if kind == "expert":
        from .expert import ExpertActor
        return ExpertActor(**kw)
    from . import contract as C
    from .protocol import HttpActor
    return HttpActor(server or "http://127.0.0.1:8770", C.ACTION_DIM)
