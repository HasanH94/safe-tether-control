"""Condition of Theorem 1: tells before deployment whether the proposed filter is safe for a drive, a rate and a set of bounds."""
import numpy as np


def check(f, v_uav):
    """Left and right side of the condition (W - eps_1 - eps_2) / 2 >= D for a ProposedFilter f and the largest rate of the
    distance between winch and UAV [m/s]. The guarantee holds if left >= right and v_uav <= f.v_max."""
    Ts, a, U = f.Ts, f.a_bar, f.u_bar
    a_max = (U + f.f_bar + f.T_bar) / f.m_lo
    w, a_min = f.v_max + v_uav, min(f.a1, f.a2)
    W = f.s_max - f.s_min - w * w / 2 / a_min
    D = Ts * (w + Ts * a_max) + w * Ts * (a_max + a) / a_min
    spread = max(f.accel_max(F) - f.accel_min(F) for F in np.linspace(-U, U, 2001))
    ds, dw = 2 * f.noise + Ts ** 2 * spread + 3 * a * Ts ** 2, Ts * spread + 4 * a * Ts
    eps = 2 * ds + (w + dw) * dw * (1 / f.a1 + 1 / f.a2)
    return dict(left=float((W - eps) / 2), right=float(D), holds=bool(f.v_max >= v_uav and (W - eps) / 2 >= D))
