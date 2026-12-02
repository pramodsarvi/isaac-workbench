"""Shared on/off switches for the locomotion env features. Used by train.py, play.py and preflight.py so the launcher
can fall back (e.g. drop terrain) with the same flags everywhere."""
FEATURES = {"contacts": "disable_contacts", "terrain": "disable_terrain", "dr": "disable_dr"}


def add_flags(p):
    p.add_argument("--no-contacts", action="store_true", help="no foot-contact sensor / gait reward (duck only)")
    p.add_argument("--no-terrain", action="store_true", help="flat plane instead of generated terrain + curriculum")
    p.add_argument("--no-dr", action="store_true", help="no domain randomisation, pushes, action delay or obs noise")


def apply_flags(cfg, a):
    off = []
    for name, method in FEATURES.items():
        if getattr(a, f"no_{name}", False) and hasattr(cfg, method):
            getattr(cfg, method)(); off.append(name)
    print("features off:", ", ".join(off) or "none", flush=True)
    return off
