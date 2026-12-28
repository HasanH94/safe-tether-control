"""Discrete-time CBF filter with the nominal model."""
import numpy as np

from ..condition import M_N
from .base import SafetyFilter


class DCBF(SafetyFilter):
    """H_j(k+1) >= decay * H_j(k) for the nominal model (Agrawal and Sreenath, RSS 2017), in closed form. The barriers keep the
    robust decelerations a1, a2, which favours this filter. Fallback: full force away from the violated limit."""

    def solve(self, L, v, F, d, dd):
        Ts, a1, a2, U = self.Ts, self.a1, self.a2, self.u_bar
        s, w = L - d, v - dd
        h1, h2 = self.H1(s, w), self.H2(s, w)
        A, B, c1, c2 = s - self.s_min, self.s_max - s, self.decay * h1, self.decay * h2
        w_lo = (c1 - A) / Ts if c1 > A else a1 * Ts - np.sqrt((a1 * Ts) ** 2 + 2 * a1 * (A - c1))
        w_hi = (B - c2) / Ts if c2 > B else -a2 * Ts + np.sqrt((a2 * Ts) ** 2 + 2 * a2 * (B - c2))
        lo, hi = max(M_N * (w_lo - w) / Ts, -U), min(M_N * (w_hi - w) / Ts, U)

        def fallback():
            if lo > U and hi >= -U: return U
            if hi < -U and lo <= U: return -U
            return U if h1 <= h2 else -U
        return lo, hi, fallback


class DelayCompensatedDCBF(DCBF):
    """The same filter at the nominal state of the next sample, which compensates the delay of the drive."""

    def solve(self, L, v, F, d, dd):
        v1 = self.clip_speed(v + self.Ts * F / M_N)
        return super().solve(L + self.Ts * v1, v1, F, d + self.Ts * dd, dd)
