"""Winch drive and cable of the digital twin."""
import numpy as np

from .condition import NOISE_MAX, NOISE_STD

G0 = 9.81


class WinchDrive:
    """DC motor with spool, explicit Euler at the control rate, with limits on current and speed (Selim et al.)."""

    def __init__(self, motor, length=0.0, m=None):
        self.p = dict(motor) if m is None else {**motor, "J": m * motor["rc"] ** 2}
        self.i, self.w, self.angle = 0.0, 0.0, length / motor["rc"]

    @property
    def length(self): return self.p["rc"] * self.angle

    @property
    def speed(self): return self.p["rc"] * self.w

    @property
    def force(self): return self.p["Kt"] * self.i / self.p["rc"]

    def voltage_for(self, force, dt):
        """Dead-beat current loop: the commanded force acts from the next sample on."""
        p = self.p
        return p["Ra"] * self.i + p["Ke"] * self.w + p["La"] * (p["rc"] * force / p["Kt"] - self.i) / dt

    def step(self, V, dt, load=0.0):
        p = self.p
        di = (V - p["Ra"] * self.i - p["Ke"] * self.w) / p["La"]
        dw = (p["Kt"] * self.i - p["Bf"] * self.w - load) / p["J"]
        self.i += di * dt
        self.w += dw * dt
        self.i = float(np.clip(self.i, -p["i_max"], p["i_max"]))
        self.w = float(np.clip(self.w, -p["w_max"], p["w_max"]))
        self.angle += self.w * dt
        if self.angle < 0.0:
            self.angle, self.w, self.i = 0.0, 0.0, 0.0


class Cable:
    """Tension of the cable: catenary, stiff elastic branch below 5 cm of slack, and a wind-driven sway mode."""

    def __init__(self, seed, gust=1.0, rho=0.03, T0=2.0, EA=20000.0, s_elastic=0.05, w_sway=1.6, damping=0.08, k_sway=6.0,
                 gust_std=3.0, gust_time=1.5):
        self.rho, self.T0, self.EA, self.s_elastic = rho, T0, EA, s_elastic
        self.w_sway, self.damping, self.k_sway = w_sway, damping, k_sway
        self.gust_std, self.gust_time = gust_std * float(gust), gust_time
        self.rng = np.random.default_rng(seed)
        self.sway, self.gust = np.zeros(2), 0.0

    def catenary(self, s, d, cos_el):
        sag = np.sqrt(3.0 * d * max(s, 1e-6) / 8.0)
        return self.rho * G0 * cos_el * d * d / (8.0 * sag)

    def tension(self, L, d, cos_el):
        s = L - d
        elastic = self.EA * (self.s_elastic - s) / d if s < self.s_elastic else 0.0
        T = self.T0 + self.catenary(max(s, self.s_elastic), d, cos_el) + elastic + self.k_sway * np.tanh(self.sway[0]) * (d / 30.0)
        return max(0.0, T)

    def step(self, dt):
        self.gust += dt * (-self.gust / self.gust_time) + self.gust_std * np.sqrt(2 * dt / self.gust_time) * self.rng.standard_normal()
        a = -2 * self.damping * self.w_sway * self.sway[1] - self.w_sway ** 2 * self.sway[0] + 0.25 * self.w_sway ** 2 * self.gust
        self.sway = self.sway + dt * np.array([self.sway[1], a])

    def tension_bound(self, s_min, d_max, cos_max):
        """Largest tension for a slack of at least s_min and a distance of at most d_max."""
        return self.T0 + self.catenary(s_min, d_max, cos_max) + self.k_sway * d_max / 30.0


def measured_length(L, kind, rng):
    """Length measurement with the error model of a plant (condition.PLANTS)."""
    if kind == "gauss":
        return L + float(np.clip(NOISE_STD * rng.standard_normal(), -NOISE_MAX, NOISE_MAX))
    if kind == "uniform":
        return L + float(rng.uniform(-NOISE_MAX, NOISE_MAX))
    return L + {"offset+": NOISE_MAX, "offset-": -NOISE_MAX}[kind]
