"""Learning controller (PI-LSTM) with its variants, and the PID reference.

Both have the same interface: command(L, v, ref, d, dd) returns the requested force; update(u_n, F, dt, blocked) receives the
force F that acts on the drive and whether the safety filter or the force limit changed the command.
"""
import numpy as np

from .condition import M_N
from .networks import Block


class PILSTM:
    """PI-LSTM of Hart et al. (2024) for the winch, with a load block that sees the tether geometry.

    law             "shadow" (proposed): shadow errors in the feedback and in the update laws;  "original": Hart et al.
    alpha, k1, k2, k4   feedback gains;   radius: radius of the projection of the weights (None: no projection)
    k_xi, threshold     leak gain and gate of the shadow states (threshold = inf: always open)
    freeze          stop the adaptation while the command is blocked
    k_eta, hedge_feedforward, hedge_feedback     options of pseudo-control hedging, see LAWS
    """

    def __init__(self, law="shadow", alpha=4.0, k1=200.0, k2=5.0, k4=0.5, m_n=M_N, radius=6.0, k_xi=400.0, threshold=10.0,
                 freeze=False, k_eta=0.0, hedge_feedforward=False, hedge_feedback=True, seed=7,
                 scale_in=((10.0,), (1.0,), (10.0, 10.0, 1.0)), scale_out=(40.0, 5.0, 10.0)):
        rng = np.random.default_rng(seed)
        self.M, self.F, self.G = [Block(n, g, si, so, rng) for n, g, si, so in zip((1, 1, 3), (0.05, 0.5, 2.0), scale_in, scale_out)]
        self.shadow = law == "shadow"
        self.alpha, self.k1, self.k2, self.k4, self.m_n, self.radius = alpha, k1, k2, k4, m_n, radius
        self.k_xi, self.threshold, self.freeze = k_xi, threshold, freeze
        self.k_eta, self.hedge_feedforward, self.hedge_feedback = k_eta, hedge_feedforward, hedge_feedback
        self.xi = self.eta = 0.0
        self.estimate = (np.nan,) * 3

    def command(self, L, v, ref, d, dd):
        Ld, dLd, ddLd = ref
        e = L - Ld
        r = (v - dLd) + self.alpha * e
        e_s, r_s = (e - self.eta, r - self.xi) if self.shadow else (e, r)
        Y = ddLd - self.alpha * (v - dLd)
        if self.hedge_feedforward:
            Y -= (self.k_xi * self.xi + self.k_eta * self.eta) / self.m_n
        M, F, G = self.estimate = self.M(np.array([L])), self.F(np.array([v])), self.G(np.array([L, d, dd]))
        self.Y, self.r_learn = Y, r_s
        e_f, r_f = (e_s, r_s) if self.hedge_feedback else (e, r)
        return float(Y * M + F + G - self.k1 * r_f - e_f - np.sign(r_f) * (self.k2 + self.k4 * abs(Y)))

    def update(self, u_n, F, dt, blocked):
        for block, Y in ((self.M, self.Y), (self.F, 1.0), (self.G, 1.0)):
            block.learn(0.0 if self.freeze and blocked else Y * self.r_learn, dt, self.radius)
        if self.shadow:
            delta = F - u_n
            leak = self.k_xi * max(0.0, 1.0 - abs(delta) / self.threshold)
            self.xi += dt * (-leak * self.xi - self.k_eta * self.eta + delta) / self.m_n
            self.eta += dt * (-self.alpha * self.eta + self.xi)


class PID:
    """PID with acceleration feedforward; the integrator stops while the command is blocked."""

    def __init__(self, kp, ki, kd, m_n=M_N):
        self.kp, self.ki, self.kd, self.m_n, self.I = kp, ki, kd, m_n, 0.0
        self.estimate = (np.nan,) * 3

    def command(self, L, v, ref, d, dd):
        self.e = L - ref[0]
        return float(self.m_n * ref[2] - self.kp * self.e - self.kd * (v - ref[1]) + self.I)

    def update(self, u_n, F, dt, blocked):
        if not blocked:
            self.I -= self.ki * self.e * dt


def _hedged_reference(wn=1.5, zeta=0.7, alpha=4.0):
    """Hedged reference model of Johnson and Calise (2003), written in the coordinates of the shadow states."""
    kp, kd = wn ** 2, 2 * zeta * wn
    return dict(threshold=np.inf, hedge_feedforward=True, k_xi=M_N * (kd - alpha), k_eta=M_N * (kp - alpha * kd + alpha ** 2))


# Ways of handling the correction of the safety filter (table of the learning laws in the paper)
LAWS = {
    "original": dict(law="original", radius=None),
    "projection": dict(law="original"),
    "frozen": dict(law="original", radius=None, freeze=True),
    "hedged_learning": dict(threshold=np.inf, k_xi=200.0, k_eta=1.0, hedge_feedback=False),      # Raguse et al. (2026)
    "hedged_reference": _hedged_reference(),                                                    # Johnson and Calise (2003)
    "shadow": dict(),                                                                           # proposed
}


def make(name, gains=None):
    """Controller by name: "pid" or a key of LAWS; gains override the defaults."""
    return PID(**gains) if name == "pid" else PILSTM(**{**LAWS[name], **(gains or {})})
