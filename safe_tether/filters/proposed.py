"""Proposed sampled-data safety filter with a guarantee (Theorem 1 of the paper)."""
from .base import SafetyFilter, highest, lowest


class ProposedFilter(SafetyFilter):
    """Bounds the slack two samples ahead for the worst admissible disturbances, because the command acts one sample late, and
    selects the closest command with H_j(k+2) >= decay * max(H_j(k+1), 0). If there is none, it brakes with full force away
    from the nearer limit. Theorem 1 covers both cases; guarantee.check tests its condition for a given drive."""

    def solve(self, L, v, F, d, dd):
        Ts, a, q = self.Ts, self.a_bar, self.d_rate_error
        v1, L1, d1, dd1 = self.predict_next(L, v, F, d, dd)
        d2 = d + 2 * Ts * (dd - q) - a * (2 * Ts) ** 2 / 2, d + 2 * Ts * (dd + q) + a * (2 * Ts) ** 2 / 2
        dd2 = dd - q - 2 * a * Ts, dd + q + 2 * a * Ts
        return self.interval(v1, L1, d1, dd1, d2, dd2)

    def interval(self, v1, L1, d1, dd1, d2, dd2):
        Ts = self.Ts
        h1, h2 = self.H1(L1[0] - d1[1], v1[0] - dd1[1]), self.H2(L1[1] - d1[0], v1[1] - dd1[0])
        need1, need2 = self.decay * max(h1, 0.0), self.decay * max(h2, 0.0)

        def safe_low(u):
            v2 = self.clip_speed(v1[0] + Ts * self.accel_min(u))
            return self.H1(L1[0] + Ts * v2 - d2[1], v2 - dd2[1]) >= need1

        def safe_high(u):
            v2 = self.clip_speed(v1[1] + Ts * self.accel_max(u))
            return self.H2(L1[1] + Ts * v2 - d2[0], v2 - dd2[0]) >= need2

        return (lowest(safe_low, self.u_bar, 40), highest(safe_high, self.u_bar, 40),
                lambda: self.u_bar if h1 <= h2 else -self.u_bar)
