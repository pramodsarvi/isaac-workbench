"""Tiny warehouse for fast scan tests (one double-sided shelf, 2 bays x 2 levels per face, one no-fly zone)."""
import copy

TINY = {
    "name": "tiny",
    "bounds": [[0, 0], [6, 0], [6, 4.4], [0, 4.4]],
    "geofence_margin": 0.4, "min_alt": 0.3, "max_alt": 2.0, "drone_radius": 0.1, "clearance": 0.2, "min_sep": 0.5,
    "pad": {"spots": [[0.8, 0.8], [0.8, 1.6], [0.8, 2.4]]},
    "shelves": {"S": {"center": [3.2, 2.2], "yaw": 0, "length": 1.6, "depth": 0.4, "height": 1.4, "bays": 2,
                      "levels": [0.2, 0.8], "faces": ["front", "back"]}},
    "labels": {"label_dz": 0.15, "qr_size": 0.12, "location_labels": True},
    "no_fly": {"door": {"center": [5.3, 2.2], "size": [0.8, 1.2]}},
    "camera": "sim",
    "cameras": {"sim": {"width": 640, "height": 480, "hfov_deg": 60, "gray": False},
                "aideck": {"width": 324, "height": 244, "hfov_deg": 87, "gray": True}},
    "scan": {"standoff": 0.55},
    "battery": {"flight_time_s": 270, "reserve_frac": 0.25, "swap_s": 5, "low_frac": 0.2},
    "stock": {
        "S.front.1.1": {"expected": {"bolts": 2}, "actual": ["bolts#1", "bolts#2"]},
        "S.front.2.2": {"expected": {"tape": 1}, "actual": []},
        "S.back.1.2": {"expected": {"pallet wrap": 2}, "actual": ["pallet wrap", "pallet wrap"]},
        "S.back.2.1": {"expected": {"gloves": 1}, "actual": ["gloves#1", "glue#1"]},
    },
}
TRUTH = {"bolts": 2, "pallet wrap": 2, "gloves": 1, "glue": 1}


def tiny(**over):
    c = copy.deepcopy(TINY)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k].update(v)
        else:
            c[k] = v
    return c
