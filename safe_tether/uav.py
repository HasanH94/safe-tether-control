"""Quadcopter that flies the recorded path while the cable pulls it and turbulence disturbs it.

Port of the Simulink model of the tethered UAV-UGV system by A. Selim: rigid body with four rotors, position and attitude
controllers, explicit Euler with a step of 1 ms. Two choices differ from the model: the drag uses the signed relative speed, and
the wind is not zero. The gyroscopic terms use the yaw-angle rate, as in the model.
"""
import numpy as np

from .condition import WINCH_OFFSET

G = 9.81
QUAD = dict(m=1.15, l=0.225, Ixx=0.0046, Iyy=0.0046, Izz=0.0091, Jr=6e-05, b=3.13e-05, d=7.5e-07, rho=1.2250,
            area=(0.1209, 0.1209, 0.1624), drag=(0.1, 0.1, 0.15))
S45 = np.sin(np.pi / 4)
KNOT, FOOT = 0.514444, 0.3048
TILT_MAX = 0.524


class AttitudePID:
    def __init__(self, P, I, D, N=100.0, limit=4.4):
        self.P, self.I, self.D, self.N, self.limit = P, I, D, N, limit
        self.integral = self.filtered = 0.0

    def __call__(self, e, h):
        derivative = self.N * (self.D * e - self.filtered)
        u = self.P * e + self.integral + derivative
        self.integral += h * self.I * e
        self.filtered += h * derivative
        return float(np.clip(u, -self.limit, self.limit))


class Dryden:
    """Low-altitude Dryden turbulence (MIL-F-8785C) for a wind speed in knots at a height of 20 ft."""

    def __init__(self, knots, rng):
        self.w20, self.rng = knots * KNOT, rng
        self.xu, self.xv, self.xw = 0.0, np.zeros(2), np.zeros(2)

    def step(self, z, V, h):
        if self.w20 <= 0:
            return np.zeros(3)
        ft, V = max(z / FOOT, 10.0), max(V, 0.5)
        sw = 0.1 * self.w20
        su = sw / (0.177 + 0.000823 * ft) ** 0.4
        Lw, Lu = ft * FOOT, ft / (0.177 + 0.000823 * ft) ** 1.2 * FOOT
        n = self.rng.standard_normal(3) / np.sqrt(h)
        tu = Lu / V
        self.xu += h * (-self.xu + su * np.sqrt(2 * Lu / (np.pi * V)) * n[0]) / tu
        out = [self.xu]
        for x, L, s, white in ((self.xv, Lu, su, n[1]), (self.xw, Lw, sw, n[2])):
            tau = L / V
            g = s * np.sqrt(L / (np.pi * V))
            x1, x2 = x
            a = (g * white - x1 - 2 * tau * x2) / tau ** 2
            out.append(x1 + np.sqrt(3) * tau * x2)
            x[0], x[1] = x1 + h * x2, x2 + h * a
        return np.array(out)


class Quadcopter:
    def __init__(self, position, knots, seed):
        self.x, self.v = np.array(position, float), np.zeros(3)
        self.angles, self.rates = np.zeros(3), np.zeros(3)                    # roll, pitch, yaw
        self.roll = AttitudePID(9.777774029690469, 16.3672126341751, 1.29567464880029)
        self.pitch = AttitudePID(9.777774029690469, 16.3672126341751, 1.29567464880029)
        self.yaw = AttitudePID(2.387, 1.393, 0.91)
        self.gust = Dryden(knots, np.random.default_rng(7000 + seed))

    def step(self, ref, ref_v, ref_a, pull, h):
        """One step towards the reference; pull: force that the cable takes from the UAV."""
        q = QUAD
        e, de = ref - self.x, ref_v - self.v
        ax = np.clip(ref_a[0] + 2 * e[0] + 3 * de[0], -3, 3)
        ay = np.clip(ref_a[1] + 2 * e[1] + 3 * de[1], -3, 3)
        az = np.clip(ref_a[2] + 20 * e[2] + 30 * de[2], -3, 3)
        phi, theta, psi = self.angles
        U1 = q["m"] * G + q["m"] * az
        U2 = self.roll(float(np.clip(-ay / G, -TILT_MAX, TILT_MAX)) - phi, h)
        U3 = self.pitch(float(np.clip(ax / G, -TILT_MAX, TILT_MAX)) - theta, h)
        U4 = self.yaw(np.arctan2(np.sin(-psi), np.cos(-psi)), h)
        # rotor speeds from the mixer, and the forces that they produce
        a1, a4, u2, u3 = U1 / (4 * q["b"]), U4 / (4 * q["d"]), U2 / 1.9919e-05, U3 / 1.9919e-05
        rotor = np.sqrt(np.maximum([a1 + u2 + u3 + a4, a1 - u2 + u3 - a4, a1 - u2 - u3 + a4, a1 + u2 - u3 - a4], 1e-6))
        o = rotor * rotor
        thrust = q["b"] * o.sum()
        tau_x = q["b"] * S45 * (o[0] - o[1] - o[2] + o[3])
        tau_y = q["b"] * S45 * (o[0] + o[1] - o[2] - o[3])
        tau_z = q["d"] * (o[0] - o[1] + o[2] - o[3])
        spin = rotor[0] - rotor[1] + rotor[2] - rotor[3]
        # rigid body
        p, r2, r = self.rates
        sp, cp, tt, ct = np.sin(phi), np.cos(phi), np.tan(theta), np.cos(theta)
        d_angles = np.array([p + sp * tt * r2 + cp * tt * r, r2 * cp - r * sp, (r2 * sp + r * cp) / ct])
        d_rates = np.array([(q["l"] * tau_x - q["Jr"] * r2 * spin + r2 * d_angles[2] * (q["Iyy"] - q["Izz"])) / q["Ixx"],
                            (q["l"] * tau_y + q["Jr"] * spin * p + p * d_angles[2] * (q["Izz"] - q["Ixx"])) / q["Iyy"],
                            (tau_z + p * r2 * (q["Ixx"] - q["Iyy"])) / q["Izz"]])
        wind = self.gust.step(self.x[2], float(np.linalg.norm(self.v)), h)
        rel = self.v - wind
        drag = 0.5 * q["rho"] * q["l"] / q["m"] * np.array([a * c for a, c in zip(q["area"], q["drag"])]) * rel * np.abs(rel)
        yaw = np.arctan2(np.sin(psi), np.cos(psi))
        f = thrust / q["m"]
        acc = np.array([f * (sp * np.sin(yaw) + cp * np.cos(yaw) * np.sin(theta)),
                        f * (-sp * np.cos(yaw) + cp * np.sin(yaw) * np.sin(theta)),
                        f * np.cos(theta) * cp - G - self.v[2]]) - drag - np.asarray(pull) / q["m"]
        v_old = self.v
        self.rates = self.rates + h * d_rates
        self.angles = self.angles + h * d_angles
        self.angles[:2] = np.clip(self.angles[:2], -TILT_MAX, TILT_MAX)
        self.v = self.v + h * acc
        self.x = self.x + h * v_old
        self.x[2] = max(self.x[2], 0.0)


class TetheredFlight:
    """Quadcopter that follows the recorded path of the mission; provides the distance to the winch, its rate and elevation."""
    SUBSTEPS, PLANNER = 20, 3.0       # integration steps per control period; bandwidth of the path planner [rad/s]

    def __init__(self, mission, Ts, knots, seed):
        self.path, self.ugv, self.Ts = mission["uav"], mission["ugv"], Ts
        self.quad = Quadcopter(self.path[0], knots, seed)
        self.ref, self.ref_v = self.path[0].copy(), np.zeros(3)
        self.k, self.d_prev = 0, None
        self._measure()

    def _winch(self, k): return self.ugv[min(k, len(self.path) - 1)] + np.array(WINCH_OFFSET)

    def _measure(self):
        rel = self.quad.x - self._winch(self.k)
        self.d = float(np.linalg.norm(rel))
        self.cos_el = float(np.linalg.norm(rel[:2]) / max(self.d, 1e-6))
        self.dd = 0.0 if self.d_prev is None else (self.d - self.d_prev) / self.Ts

    def step(self, tension):
        k, k1 = min(self.k, len(self.path) - 1), min(self.k + 1, len(self.path) - 1)
        h, wn = self.Ts / self.SUBSTEPS, self.PLANNER
        for j in range(self.SUBSTEPS):
            a = j / self.SUBSTEPS
            ref_a = wn ** 2 * ((1 - a) * self.path[k] + a * self.path[k1] - self.ref) - 2 * wn * self.ref_v
            rel = self.quad.x - ((1 - a) * self._winch(k) + a * self._winch(k1))
            self.quad.step(self.ref.copy(), self.ref_v.copy(), ref_a, tension * rel / max(np.linalg.norm(rel), 1e-6), h)
            self.ref_v = self.ref_v + h * ref_a
            self.ref = self.ref + h * self.ref_v
        self.d_prev = self.d
        self.k += 1
        self._measure()
