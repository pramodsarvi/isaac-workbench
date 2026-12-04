"""Shared CLI plumbing for scripts/{collect_vla_demos,evaluate_vla,run_vla}.py. Isaac is imported only for --backend isaac."""
import argparse
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def base_parser(doc):
    p = argparse.ArgumentParser(description=doc)
    p.add_argument("--backend", choices=["mock", "isaac"], default="mock",
                   help="mock = CPU numpy stand-in (plumbing + safety; --body controller uses the real CascadedPID); "
                        "isaac = the Isaac scene (needs a GPU box)")
    p.add_argument("--body", choices=["kinematic", "controller"], default="kinematic", help="mock body model")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--usd", default=os.path.join(ROOT, "assets/usd/crazyflie/cf2.usda"))
    p.add_argument("--primitive", action="store_true", help="isaac: box stand-in body, ignore the USD")
    p.add_argument("--warehouse", default=None, help="fence from this config (e.g. config/warehouse.yaml) instead of the demo room")
    return p


def start_isaac_if_needed(p):
    """Returns (args, app_or_None)."""
    a = p.parse_args()
    if a.backend != "isaac":
        return a, None
    from isaacsim import SimulationApp          # must precede any omni / pxr import
    return a, SimulationApp({"headless": a.headless})


def make_fence(a):
    from .safety import RectFence, WarehouseFence
    if not a.warehouse:
        return RectFence()
    from ..scan import warehouse
    return WarehouseFence(warehouse.load(a.warehouse))


def make_env(a, heldout_phrasing=False):
    fence = make_fence(a)
    if a.backend == "mock":
        from .env import MockCfEnv
        return MockCfEnv(body=a.body, fence=fence, heldout_phrasing=heldout_phrasing)
    from .isaac_env import IsaacCfEnv
    usd = None if a.primitive or not os.path.exists(a.usd) else a.usd
    return IsaacCfEnv(fence=fence, usd_path=usd, heldout_phrasing=heldout_phrasing)


def make_governor(a):
    from .safety import Governor
    return Governor(make_fence(a))


def make_actor(kind, server=None, **kw):
    if kind == "expert":
        from .expert import ExpertActor
        return ExpertActor(**kw)
    from . import contract as C
    from .protocol import HttpActor
    return HttpActor(server or "http://127.0.0.1:8770", C.ACTION_DIM)
