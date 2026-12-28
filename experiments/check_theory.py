"""Check the condition of Theorem 1 for the ten operating conditions and the sixteen drives, and test the lemmas numerically.

The test draws random and extreme states, disturbances and commands within the assumptions and evaluates the two inequalities on
which the proof rests: full braking never reduces the protected barrier, and the filter never overestimates a barrier.
"""
import numpy as np
from common import CONDITIONS

from safe_tether.condition import M_HI, M_LO, NOISE_MAX, S_MAX, S_MIN
from safe_tether.filters import ProposedFilter
from safe_tether.guarantee import check
from safe_tether.mission import load
from safe_tether.worst_case import RATES, SPEEDS, T_BAR, V_UAV, drive_bounds


def lemmas(f, v_uav, n=20000, seed=1):
    """Smallest margins of the two inequalities; both must not be negative."""
    rng, Ts = np.random.default_rng(seed), f.Ts
    ends = lambda a, b: rng.choice([a, b, rng.uniform(a, b)])
    clip = lambda x, b: min(max(x, -b), b)
    brake = bound = np.inf

    def step(s, v, dd, F, m):
        dd1 = clip(dd + ends(-f.a_bar * Ts, f.a_bar * Ts), v_uav)
        v1 = clip(v + Ts / m * (F - ends(-f.f_bar, f.f_bar) - ends(0, f.T_bar)), f.v_max)
        return s + Ts * (v1 - dd1), v1, dd1

    for _ in range(n):
        m, s, v, dd = ends(M_LO, M_HI), rng.uniform(S_MIN, S_MAX), ends(-f.v_max, f.v_max), ends(-v_uav, v_uav)
        H = lambda x: (f.H1(x[0], x[1] - x[2]), f.H2(x[0], x[1] - x[2]))
        now = H((s, v, dd))
        brake = min(brake, H(step(s, v, dd, f.u_bar, m))[0] - now[0], H(step(s, v, dd, -f.u_bar, m))[1] - now[1])
        F = ends(-f.u_bar, f.u_bar)
        v1, L1, d1, dd1 = f.predict_next(s + ends(-NOISE_MAX, NOISE_MAX), v, F, 0.0, dd)
        H1, H2 = H(step(s, v, dd, F, m))
        bound = min(bound, H1 - f.H1(L1[0] - d1[1], v1[0] - dd1[1]), H2 - f.H2(L1[1] - d1[0], v1[1] - dd1[0]))
    return brake, bound


if __name__ == "__main__":
    print("operating conditions" + " " * 6 + "left    right   guarantee")
    for c in CONDITIONS:
        r = check(ProposedFilter(**c.bounds(T_BAR)), np.abs(load(c)["dd"]).max())
        print(f"  {c.name:20s} {r['left']:7.3f} {r['right']:7.3f}   {'yes' if r['holds'] else 'no'}")
    print("drives of the worst-case test")
    for rate in RATES:
        for v in SPEEDS:
            f = ProposedFilter(**drive_bounds(rate, v))
            r = check(f, V_UAV)
            print(f"  {rate} Hz, {v} m/s".ljust(23) + f"{r['left']:7.3f} {r['right']:7.3f}   {'yes' if r['holds'] else 'no'}", end="")
            print("   smallest margins of the lemmas %.1e %.1e" % lemmas(f, V_UAV) if r["holds"] else "", flush=True)
