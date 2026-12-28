"""Published continuous-time CBF filters, applied to the braking barriers of base.py.

Each filter requires dH_j/dt + gamma H_j >= 0 for all states of a box; the papers differ in the box and in the disturbance:

    MeasurementRobust     Cosner et al. (2021)       measurement error
    RobustSampledData     Oruganti et al. (2024)     measurement error and motion within one period, with disturbance bounds
    InputDelay            Molnar et al. (2023)       error of the state predicted over the delay
    SampledDataDelay      Singletary et al. (2020)   error of the predicted state and motion within one period

The worst state of the box is computed exactly; the papers use Lipschitz constants, which is more conservative. Only
RobustSampledData has a model of the plant uncertainty, so the other barriers use the nominal deceleration u_bar / m_n.
The papers define no command for infeasible samples. We apply the force with the smallest violation of both conditions.
gamma_Ts is the decay rate multiplied by the sampling period; it is tuned per condition.
"""
import numpy as np

from ..condition import M_N
from .base import SafetyFilter, highest, lowest


class _BoxFilter(SafetyFilter):
    predicts = False        # box around the predicted state instead of the measured one
    moves = False           # box grows by the motion within one period
    disturbed = False       # model with the bounds on inertia, friction, tension and UAV acceleration

    def __init__(self, gamma_Ts=0.4, **bounds):
        super().__init__(**bounds)
        self.gamma = gamma_Ts / self.Ts
        if not self.disturbed:
            self.a1 = self.a2 = self.u_bar / M_N

    def solve(self, L, v, F, d, dd):
        if self.predicts:
            v1, L1, d1, dd1 = self.predict_next(L, v, F, d, dd)
            box = L1[0] - d1[1], L1[1] - d1[0], v1[0] - dd1[1], v1[1] - dd1[0]
        else:
            s, w, q = L - d, v - dd, self.d_rate_error
            box = s - self.noise, s + self.noise, w - q, w + q
        c1, c2 = (lambda u: self.condition(u, box, True)), (lambda u: self.condition(u, box, False))
        lo, hi = lowest(lambda u: c1(u) >= 0, self.u_bar, 30), highest(lambda u: c2(u) >= 0, self.u_bar, 30)
        return lo, hi, lambda: self.smallest_violation(c1, c2)

    def condition(self, u, box, lower):
        """min over the box of dH/dt + gamma H, for H1 (lower) or H2."""
        s_lo, s_hi, w_lo, w_hi = box
        acc_lo, acc_hi = (self.accel_min(u) - self.a_bar, self.accel_max(u) + self.a_bar) if self.disturbed else (u / M_N, u / M_N)
        if self.moves:
            w_lo, w_hi = w_lo + min(0., self.Ts * acc_lo), w_hi + max(0., self.Ts * acc_hi)
            s_lo, s_hi = s_lo + self.Ts * min(0., w_lo), s_hi + self.Ts * max(0., w_hi)
        if lower:
            f = lambda w: w + (max(0., -w) / self.a1) * acc_lo + self.gamma * self.H1(s_lo, w)
        else:
            f = lambda w: -w - (max(0., w) / self.a2) * acc_hi + self.gamma * self.H2(s_hi, w)
        return min(f(w_lo), f(w_hi), f(0.) if w_lo < 0 < w_hi else np.inf)       # concave on each side of w = 0

    def smallest_violation(self, c1, c2):
        a, b = -self.u_bar, self.u_bar
        for _ in range(30):
            m = .5 * (a + b)
            a, b = (a, m) if c1(m) >= c2(m) else (m, b)
        return .5 * (a + b)


class MeasurementRobust(_BoxFilter):
    """Cosner et al., "Measurement-robust control barrier functions", 2021."""


class RobustSampledData(_BoxFilter):
    """Oruganti et al., robust sampled-data CBF, 2024."""
    moves = disturbed = True


class InputDelay(_BoxFilter):
    """Molnar et al., CBF for input delay with a bounded prediction error, 2023."""
    predicts = True


class SampledDataDelay(_BoxFilter):
    """Singletary et al., sampled-data CBF with input delay and state uncertainty, 2020."""
    predicts = moves = True
