"""Recorded warehouse inspection mission of the digital twin and the two length requests.

data/mission_<rate>hz.npz contains the positions of the UAV and the UGV ("uav", "ugv"), their target positions ("uavT",
"ugvT"), the distance d between winch and UAV and the distance Lref between the two targets, sampled at the control rate.
"""
from pathlib import Path

import numpy as np

from .condition import S_SAFE, WINCH_OFFSET

DATA = Path(__file__).resolve().parents[1] / "data"


def load(cond):
    """Mission for a condition: distance d, its backward difference dd, elevation, and the unsafe request."""
    S = dict(np.load(DATA / f"mission_{cond.rate}hz.npz"))
    if cond.speed != 1:               # the same path, flown faster
        t = S.pop("t")
        tn = np.arange(0, t[-1] / float(cond.speed), cond.Ts)
        S = {k: np.interp(tn * float(cond.speed), t, v) if v.ndim == 1 else
             np.stack([np.interp(tn * float(cond.speed), t, v[:, j]) for j in range(v.shape[1])], 1) for k, v in S.items()}
        S["t"] = tn
    rel = S["uav"] - (S["ugv"] + np.array(WINCH_OFFSET))
    S["cos_el"] = np.linalg.norm(rel[:, :2], axis=1) / np.maximum(S["d"], 1e-6)
    S["dd"] = np.concatenate([[0.0], np.diff(S["d"]) / cond.Ts])
    S["unsafe"] = _smooth(S["Lref"], S["d"][0] + S_SAFE, cond.Ts)
    return S


def _smooth(target, x, Ts, wn=1.5):
    """Critically damped prefilter: request, its rate and its acceleration."""
    out, v = np.zeros((len(target), 3)), 0.0
    for k, r in enumerate(target):
        a = wn ** 2 * (r - x) - 2 * wn * v
        out[k] = x, v, a
        v += Ts * a
        x += Ts * v
    return out
