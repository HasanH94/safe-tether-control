"""Continuous-time winch with an aggressive mission, used to measure what the learning controller learns behind a safety filter.

The nominal inertia is wrong (2.0 instead of 2.1 kg). The operator asks for a taut cable at 25-31 s and for too much slack at
36-41 s. The filter is the continuous-time counterpart of the proposed one: dH_j/dt >= -gamma H_j for all disturbances.
"""
import numpy as np

from .condition import S_MAX, S_MIN, S_SAFE, T_BREAK
from .controllers import LAWS, PILSTM
from .plant import Cable

MASS, U_BAR, M_LO, M_HI, A_BAR, V_MAX, GAMMA = 2.1, 100.0, 1.8, 2.4, 4.0, 20.0, 2.0
WINDOWS = [(25.0, 26.0, 30.0, 31.0, 0.1), (36.0, 37.0, 40.0, 41.0, 3.6)]      # ramp in, ramp out, requested slack
WAYPOINTS = np.array([[4, 0, 3], [4, 0, 3], [6, 0, 20], [18, 4, 22], [18, 4, 22], [24, 6, 32], [24, 6, 32], [10, 2, 14],
                      [10, 2, 14], [16, 0, 24], [8, 0, 8], [8, 0, 8]], float)
TIMES = np.array([0, 2, 12, 22, 26, 31, 35, 41, 44, 49, 56, 60], float)
GAINS = dict(k1=20.0, k2=2.0, k4=0.2, m_n=2.0, k_xi=10.0, threshold=1.0, scale_in=((20.0,), (5.0,), (20.0, 20.0, 5.0)), scale_out=(1.0, 1.0, 1.0))


def quintic(x, h):
    return 10 * x ** 3 - 15 * x ** 4 + 6 * x ** 5, (30 * x ** 2 - 60 * x ** 3 + 30 * x ** 4) / h, (60 * x - 180 * x ** 2 + 120 * x ** 3) / h ** 2


def distance(t):
    """Distance between winch and UAV, its first two derivatives, and the cosine of the elevation."""
    k = max(np.searchsorted(TIMES, t, side="right") - 1, 0)
    if k >= len(TIMES) - 1:
        p, v, a = WAYPOINTS[-1].copy(), np.zeros(3), np.zeros(3)
    else:
        h, D = TIMES[k + 1] - TIMES[k], WAYPOINTS[k + 1] - WAYPOINTS[k]
        s, ds, dds = quintic((t - TIMES[k]) / h, h)
        p, v, a = WAYPOINTS[k] + s * D, ds * D, dds * D
    d = np.linalg.norm(p)
    dd = p @ v / d
    return d, dd, (v @ v + p @ a - dd ** 2) / d, np.linalg.norm(p[:2]) / d


def requested_slack(t):
    def ramp(a, b):
        return (0.0, 0.0, 0.0) if t <= a else (1.0, 0.0, 0.0) if t >= b else quintic((t - a) / (b - a), b - a)
    out = np.array([S_SAFE, 0.0, 0.0])
    for a, b, c, d, level in WINDOWS:
        out += (level - S_SAFE) * (np.array(ramp(a, b)) - np.array(ramp(c, d)))
    return out


class ContinuousFilter:
    def __init__(self, f_bar, T_bar):
        self.f_bar, self.T_bar = f_bar, T_bar
        self.a1 = (U_BAR - f_bar - T_bar) / M_HI - A_BAR
        self.a2 = (U_BAR - f_bar) / M_HI - A_BAR

    def __call__(self, u, s, w):
        H1 = (s - S_MIN) - max(0.0, -w) ** 2 / (2 * self.a1)
        H2 = (S_MAX - s) - max(0.0, w) ** 2 / (2 * self.a2)
        lo, hi = -U_BAR, U_BAR
        if w < 0:
            y = self.a1 * (1.0 - GAMMA * max(H1, 0.0) / (-w)) + A_BAR
            lo = max(lo, (y * M_HI if y >= 0 else y * M_LO) + self.f_bar + self.T_bar)
        if w > 0:
            y = self.a2 * (GAMMA * max(H2, 0.0) / w - 1.0) - A_BAR
            hi = min(hi, (y * M_LO if y >= 0 else y * M_HI) - self.f_bar)
        return float(np.clip(u, lo, hi))


def simulate(law="shadow", seed=0, T=60.0, dt=1e-3, substeps=4):
    """Simulate a learning law of controllers.LAWS ("original", "projection", "frozen", "shadow")."""
    cable, rng, disturbance = Cable(100 + seed), np.random.default_rng(200 + seed), 0.0
    grid = np.array([distance(t) for t in np.arange(0, T, dt)])
    f = ContinuousFilter(0.8 * V_MAX + 2.0 + 1.0, cable.tension_bound(S_MIN - 0.05, grid[:, 0].max(), grid[:, 3].max()))
    ctrl = PILSTM(**{**LAWS[law], **GAINS})
    friction = lambda v: 0.8 * v + 2.0 * np.tanh(v / 0.05)
    L, v = grid[0, 0] + S_SAFE, grid[0, 1]
    n = int(round(T / dt))
    R = {k: np.zeros(n) for k in ("t", "L", "request", "slack", "u", "u_n", "inertia", "load", "true_load")}
    for k in range(n):
        t = k * dt
        d, dd, ddd, cos_el = distance(t)
        ref = np.array([d, dd, ddd]) + requested_slack(t)
        u_n = ctrl.command(L, v, ref, d, dd)
        u = f(float(np.clip(u_n, -U_BAR, U_BAR)), L - d, v - dd)
        ctrl.update(u_n, u, dt, blocked=abs(u - u_n) > 1e-9)
        load = friction(v) + disturbance + cable.tension(L, d, cos_el)
        for key, x in zip(R, (t, L, ref[0], L - d, u, u_n, ctrl.estimate[0], ctrl.estimate[1] + ctrl.estimate[2], load)):
            R[key][k] = x
        h = dt / substeps
        for j in range(substeps):
            d_j, _, _, cos_j = distance(t + j * h)
            tension = cable.tension(L, d_j, cos_j)
            assert tension <= T_BREAK, "the cable breaks"
            v += h * (u - friction(v) - tension - disturbance) / MASS
            L += h * v
            cable.step(h)
        disturbance += dt * (-disturbance / 0.5) + 0.6 * np.sqrt(dt) * rng.standard_normal()
        disturbance = float(np.clip(disturbance, -1.0, 1.0))
    return R
