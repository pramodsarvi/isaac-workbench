"""Planar four-bar leg kinematics of NavBot-EN01, measured from the open-source CAD (OriginalRobotModel.stp).

Plane frame (per leg, identical for left/right): x = forward, z = up, metres. Hole-axis positions below were read
from the STEP file's cylindrical faces at the CAD pose (hip angle 0), accurate to ~0.1 mm.

Linkage (a standard crank-rocker four-bar, wheel carried on the coupler):
  S  servo (hip) axis, fixed on the body           crank  S->K  = thigh, driven by the servo (angle `theta`)
  K  knee pivot (thigh end / calf)                 coupler K->P is a rigid arm of the calf; the wheel axle W is on the calf too
  P  calf pivot where the aux rod attaches
  B  rod's fixed pivot on the body (torsion-spring housing)    rod  B->P (passive)
Closing the loop: |K-P| = L_KP, |B-P| = L_ROD  =>  P is a circle intersection, the calf angle follows, the wheel follows.
"""
import numpy as np

MM = 1e-3
S = np.array([-4.8, 15.5]) * MM
B = np.array([12.9, 31.7]) * MM
K0 = np.array([43.8, -3.1]) * MM       # CAD pose (theta = 0)
P0 = np.array([55.1, 1.1]) * MM
W0 = np.array([-2.9, -20.9]) * MM      # wheel axle
WHEEL_RADIUS = 18.5 * MM
WHEEL_WIDTH = 13.0 * MM

L_THIGH = float(np.linalg.norm(K0 - S))
L_KP = float(np.linalg.norm(P0 - K0))
L_ROD = float(np.linalg.norm(P0 - B))
_PHI0 = np.arctan2(*(P0 - K0)[::-1])     # calf reference angle at the CAD pose


def _rot(a, v):
    c, s = np.cos(a), np.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def _circle_pts(c1, r1, c2, r2):
    d = np.linalg.norm(c2 - c1)
    if d > r1 + r2 or d < abs(r1 - r2) or d == 0: return None
    a = (r1 ** 2 - r2 ** 2 + d ** 2) / (2 * d); h2 = r1 ** 2 - a ** 2
    if h2 < 0: return None
    h = np.sqrt(h2); u = (c2 - c1) / d; m = c1 + a * u; n = np.array([-u[1], u[0]])
    return m + h * n, m - h * n


def _cross2(a, b):
    """z-component of the 2-D cross product (np.cross no longer accepts 2-D vectors in numpy >= 2.5)."""
    return a[0] * b[1] - a[1] * b[0]


def fk(theta):
    """Hip angle (rad, CCW in the x-z plane, 0 = CAD pose) -> dict(K, P, phi, W, ok). `phi` = calf rotation vs CAD pose."""
    K = S + _rot(theta, K0 - S)
    pts = _circle_pts(K, L_KP, B, L_ROD)
    if pts is None: return {"ok": False}
    # pick the assembly branch of the CAD pose: P0 lies on the side of line K->B with this sign
    ref = np.sign(_cross2(B - K0, P0 - K0))
    P = next((p for p in pts if np.sign(_cross2(B - K, p - K)) == ref), pts[0])
    phi = np.arctan2(*(P - K)[::-1]) - _PHI0
    W = K + _rot(phi, W0 - K0)
    return {"ok": True, "K": K, "P": P, "phi": float(phi), "W": W}


def transmission_angle(theta):
    """Angle at P between coupler and rod; near 0/180 deg the linkage is about to lock."""
    f = fk(theta)
    if not f["ok"]: return 0.0
    a, b = f["K"] - f["P"], B - f["P"]
    return float(np.degrees(np.arccos(np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1))))


def feasible_range(min_trans_deg=25.0, step_deg=0.25):
    """Contiguous hip-angle interval around the CAD pose where the loop closes with a safe transmission angle."""
    def ok(t): return fk(t)["ok"] and min_trans_deg <= transmission_angle(t) <= 180 - min_trans_deg
    lo = hi = 0.0
    while ok(lo - np.radians(step_deg)) and lo > -np.pi: lo -= np.radians(step_deg)
    while ok(hi + np.radians(step_deg)) and hi < np.pi: hi += np.radians(step_deg)
    return lo, hi


def wheel_rel_hip(theta):
    """Wheel axle position relative to the hip axis (x forward, z up) [m]."""
    return fk(theta)["W"] - S


def leg_length(theta): return float(np.linalg.norm(wheel_rel_hip(theta)))


def jacobian(theta, eps=1e-5):
    """d(wheel position)/d(theta) [m/rad]."""
    return (wheel_rel_hip(theta + eps) - wheel_rel_hip(theta - eps)) / (2 * eps)


def ik_leg_length(length, lo=None, hi=None):
    """Hip angle giving the requested hip->wheel distance (bisection; leg length must be monotonic over the range)."""
    if lo is None or hi is None: lo, hi = feasible_range()
    f = lambda t: leg_length(t) - length
    if f(lo) * f(hi) > 0: raise ValueError(f"length {length:.3f} outside [{leg_length(lo):.3f}, {leg_length(hi):.3f}]")
    for _ in range(60):
        m = 0.5 * (lo + hi)
        if f(lo) * f(m) <= 0: hi = m
        else: lo = m
    return 0.5 * (lo + hi)
