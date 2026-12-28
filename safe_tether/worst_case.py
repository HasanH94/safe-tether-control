"""Worst-case test: every disturbance stays within its declared bound but acts against the safety filter.

Half of the episodes are targeted: the command pushes the slack with full force towards one limit, the measurement error hides
the approach, the UAV accelerates away, and friction and tension help the approach. The other half draws extreme values at random.
"""
import numpy as np

from .condition import M_HI, M_LO, MOTOR, NOISE_MAX, S_MAX, S_MIN, T_BREAK

RATES, SPEEDS = (50, 25, 20, 10), (1.25, 2.5, 3.0, 5.0)      # control rate [Hz] and payout speed limit [m/s] of the 16 drives
T_BAR, V_UAV, A_UAV = 6.25, 0.47, 6.0                        # bounds on the tension and on the motion of the UAV
DURATION, EPISODES, SEEDS = 30.0, 200, range(10)


def drive_bounds(rate, v_max):
    """Bounds of a drive. The force limit gives every drive the worst-case braking distance of the nominal one."""
    friction = lambda v: MOTOR["Bf"] / MOTOR["rc"] ** 2 * v + 1.0
    U0, v0 = MOTOR["Kt"] * MOTOR["i_max"] / MOTOR["rc"], MOTOR["rc"] * MOTOR["w_max"]
    distance = v0 ** 2 / (2 * ((U0 - friction(v0) - T_BAR) / M_HI - A_UAV))
    U = U0 if v_max == v0 else M_HI * (v_max ** 2 / (2 * distance) + A_UAV) + friction(v_max) + T_BAR
    return dict(Ts=1.0 / rate, u_bar=U, v_max=v_max, f_bar=friction(v_max), a_bar=A_UAV, T_bar=T_BAR)


def episode(f, rng, targeted):
    """One episode with the filter f; returns the largest violation of the band [m] (negative: distance kept),
    whether the cable broke, and the numbers of infeasible samples and of all samples."""
    Ts, U, f_bar = f.Ts, f.u_bar, f.f_bar
    m = rng.choice([M_LO, M_HI]) if targeted else rng.uniform(M_LO, M_HI)
    low = rng.random() < 0.5                                 # limit under attack
    d, dd = 20.0, rng.uniform(-V_UAV, V_UAV)
    L, v, F, worst = d + rng.uniform(S_MIN + 0.5, S_MAX - 0.5), 0.0, 0.0, -np.inf
    infeasible, steps = 0, int(DURATION / Ts)
    for k in range(steps):
        s = L - d
        if k >= 2:
            worst = max(worst, S_MIN - s, s - S_MAX)
        if targeted:
            q = 1 if low else -1
            noise, u_n, a_uav, friction, T = q * NOISE_MAX, -q * U, q * A_UAV, q * f_bar, T_BAR if low else 0.0
            if rng.random() < 0.01:
                low = not low
        else:
            noise = rng.choice([-NOISE_MAX, NOISE_MAX, rng.uniform(-NOISE_MAX, NOISE_MAX)])
            u_n = rng.choice([-U, U])
            a_uav = rng.choice([-A_UAV, A_UAV, rng.uniform(-A_UAV, A_UAV)])
            friction = rng.uniform(-f_bar, f_bar)
            T = rng.choice([0.0, T_BAR, rng.uniform(0, T_BAR)])
        if s < 0.05:                                         # taut cable
            T = 2.0 + 20000.0 * (0.05 - s) / d
            if T > T_BREAK:
                return worst, True, infeasible, k
        elif s < S_MIN:
            T = T_BAR
        u, feasible = f(u_n, L + noise, v, F, d, dd)
        infeasible += not feasible
        v = float(np.clip(v + Ts * (F - friction - T) / m, -f.v_max, f.v_max))      # the previous command acts now
        L, F = L + Ts * v, u
        dd = float(np.clip(dd + Ts * a_uav, -V_UAV, V_UAV))
        d += Ts * dd
    return worst, False, infeasible, steps


def run_drive(make, rate, v_max, seed, episodes=EPISODES):
    """Episodes of one drive and seed. make(bounds) builds the filter. Every filter faces the same random numbers."""
    f, rng = make(drive_bounds(rate, v_max)), np.random.default_rng(1000 * rate + int(100 * v_max) + seed)
    R = [episode(f, rng, e % 2 == 0) for e in range(episodes)]
    return dict(rate=rate, v_max=v_max, seed=seed, episodes=episodes, unsafe=int(sum(r[0] > 1e-12 for r in R)),
                broken=int(sum(r[1] for r in R)), depth=float(max(r[0] for r in R)), infeasible=int(sum(r[2] for r in R)), samples=int(sum(r[3] for r in R)))
