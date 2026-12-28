"""Common part of all safety filters: bounds of the drive and the braking barriers

    H1(s, w) = s - s_min - max(0, -w)^2 / (2 a1),      H2(s, w) = s_max - s - max(0, w)^2 / (2 a2),

with the slack s, its rate w, and the slack accelerations a1, a2 that full force guarantees.
"""
from typing import NamedTuple

import numpy as np

from ..condition import DECAY, M_HI, M_LO, NOISE_MAX, S_MAX, S_MIN


class Decision(NamedTuple):
    u: float            # force to apply
    feasible: bool      # False: no force within the motor limit satisfies the condition of the filter


class SafetyFilter:
    def __init__(self, Ts, u_bar, v_max, f_bar, a_bar, T_bar, decay=DECAY, margin=0.0, m_lo=M_LO, m_hi=M_HI, use_fallback=True):
        self.Ts, self.u_bar, self.v_max, self.f_bar, self.a_bar, self.T_bar = Ts, u_bar, v_max, f_bar, a_bar, T_bar
        self.m_lo, self.m_hi, self.noise, self.d_rate_error = m_lo, m_hi, NOISE_MAX, a_bar * Ts
        self.s_min, self.s_max = S_MIN + margin, S_MAX - margin
        self.decay, self.use_fallback = decay, use_fallback
        self.a1 = (u_bar - f_bar - T_bar) / m_hi - a_bar
        self.a2 = (u_bar - f_bar) / m_hi - a_bar
        assert min(self.a1, self.a2) > 0, "the motor cannot brake against the declared disturbances"

    def H1(self, s, w): return (s - self.s_min) - max(0.0, -w) ** 2 / (2 * self.a1)
    def H2(self, s, w): return (self.s_max - s) - max(0.0, w) ** 2 / (2 * self.a2)
    def clip_speed(self, v): return min(max(v, -self.v_max), self.v_max)

    def accel_min(self, F):
        """Smallest payout acceleration for the force F over all admissible inertias, frictions and tensions."""
        N = F - self.f_bar - self.T_bar
        return N / self.m_hi if N >= 0 else N / self.m_lo

    def accel_max(self, F):
        N = F + self.f_bar
        return N / self.m_lo if N >= 0 else N / self.m_hi

    def predict_next(self, L, v, F, d, dd):
        """Bounds at the next sample, which the force F that already acts determines: speed, length, distance, distance rate."""
        Ts, a, q = self.Ts, self.a_bar, self.d_rate_error
        v_lo, v_hi = self.clip_speed(v + Ts * self.accel_min(F)), self.clip_speed(v + Ts * self.accel_max(F))
        return ((v_lo, v_hi),
                (L - self.noise + Ts * v_lo, L + self.noise + Ts * v_hi),
                (d + Ts * (dd - q) - a * Ts ** 2 / 2, d + Ts * (dd + q) + a * Ts ** 2 / 2),
                (dd - q - a * Ts, dd + q + a * Ts))

    def __call__(self, u_n, L, v, F, d, dd):
        """Filter the command u_n (within the motor limit). L, v: measured length and speed; F: force that acts now;
        d, dd: distance between winch and UAV and its rate."""
        lo, hi, fallback = self.solve(L, v, F, d, dd)
        if lo <= hi:
            return Decision(float(np.clip(u_n, lo, hi)), True)
        return Decision(float(fallback() if self.use_fallback else np.clip(u_n, -self.u_bar, self.u_bar)), False)

    def solve(self, L, v, F, d, dd):
        """Interval [lo, hi] of safe forces (lo > hi: infeasible) and a function that returns the fallback force."""
        raise NotImplementedError


def lowest(ok, u_bar, steps):
    """Smallest force in [-u_bar, u_bar] with ok(u), for a condition that is monotone in u; inf if there is none."""
    if not ok(u_bar): return np.inf
    if ok(-u_bar): return -u_bar
    a, b = -u_bar, u_bar
    for _ in range(steps):
        c = 0.5 * (a + b)
        a, b = (a, c) if ok(c) else (c, b)
    return b


def highest(ok, u_bar, steps):
    if not ok(-u_bar): return -np.inf
    if ok(u_bar): return u_bar
    a, b = -u_bar, u_bar
    for _ in range(steps):
        c = 0.5 * (a + b)
        a, b = (c, b) if ok(c) else (a, c)
    return a
