"""Predictive safety filter."""
import numpy as np

from ..condition import M_N
from .base import SafetyFilter


class Predictive(SafetyFilter):
    """Wabersich and Zeilinger (2021): the closest first command for which the nominal model, including the delay, stays in the
    band over the horizon and ends in the set H1, H2 >= 0. All constraints are monotone in the first command, and full braking
    is optimal afterwards, so the problem is solved exactly without an optimisation solver."""

    def __init__(self, horizon=25, **bounds):
        super().__init__(**bounds)
        self.a1 = self.a2 = self.u_bar / M_N
        self.steps = np.arange(2, horizon + 1)

    def solve(self, L, v, F, d, dd):
        Ts, U = self.Ts, self.u_bar
        v1 = self.clip_speed(v + Ts * F / M_N)
        s1, w1 = L + Ts * v1 - d - Ts * dd, self.clip_speed(v1) - dd
        lo, hi = self._first_command(s1, w1, +1), self._first_command(s1, w1, -1)
        h1, h2 = self.H1(s1, w1), self.H2(s1, w1)

        def fallback():
            if lo is not None and hi is not None: return .5 * (lo + hi)
            return U if lo is None and (hi is not None or h1 <= h2) else -U
        return np.inf if lo is None else lo, -np.inf if hi is None else hi, fallback

    def _first_command(self, s1, w1, sign):
        """Weakest first command that respects the lower (sign = 1) or the upper limit (sign = -1); None if there is none."""
        Ts, U, i = self.Ts, self.u_bar, self.steps
        a, n = U / M_N, i[-1]
        path = s1 + (i - 1) * Ts * w1 + sign * a * Ts ** 2 * ((i - 1) * (i - 2) / 2)       # full braking after the first step
        room = path - self.s_min if sign > 0 else self.s_max - path
        need = max(np.max(-room / ((i - 1) * Ts ** 2 / M_N)), -U)

        def terminal(x):
            s = path[-1] + sign * (n - 1) * Ts ** 2 * x / M_N
            w = w1 + sign * Ts * (x / M_N + (n - 2) * a)
            return self.H1(s, w) if sign > 0 else self.H2(s, w)
        if need > U or terminal(U) < 0: return None
        if terminal(need) < 0:
            lo, hi = need, U
            for _ in range(30):
                m = .5 * (lo + hi)
                lo, hi = (lo, m) if terminal(m) >= 0 else (m, hi)
            need = hi
        return sign * need
