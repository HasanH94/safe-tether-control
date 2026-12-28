"""Worst-case disturbances on sixteen drives, 2000 episodes of 30 s per filter and drive.

filters      all filters; three decay rates for the published CBF filters
margins      delay-compensated DCBF with safety margins from 0 to 30 cm
no_fallback  the closest published filters without their fallback
ablation     the proposed filter with one element removed
"""
import numpy as np
from common import arguments, run_all, save

from safe_tether import filters
from safe_tether.condition import M_N
from safe_tether.filters import DelayCompensatedDCBF, ProposedFilter
from safe_tether.worst_case import RATES, SEEDS, SPEEDS, run_drive


class Ablated(ProposedFilter):
    """Proposed filter without one of its elements."""

    def __init__(self, without, **bounds):
        super().__init__(use_fallback=without != "fallback", **bounds)
        self.without = without
        if without == "measurement noise": self.noise = 0.
        if without == "UAV acceleration": self.a_bar = self.d_rate_error = 0.
        if without == "plant uncertainty": self.m_lo, self.m_hi, self.f_bar, self.T_bar = M_N, M_N, 0., 0.
        if without == "stopping distance": self.a1 = self.a2 = np.inf

    def solve(self, L, v, F, d, dd):
        if self.without != "actuation delay": return super().solve(L, v, F, d, dd)
        Ts, q = self.Ts, self.d_rate_error                  # the command is assumed to act during the current sample
        return self.interval((v, v), (L - self.noise, L + self.noise), (d, d), (dd, dd), (d + Ts * (dd - q), d + Ts * (dd + q)), (dd - q, dd + q))


ELEMENTS = ("nothing", "plant uncertainty", "UAV acceleration", "measurement noise", "fallback", "stopping distance", "actuation delay")
CASES = [("filters", f, None) for f in ("dcbf", "dcbf_delay", "predictive", "proposed")]
CASES += [("filters", f, g) for f in filters.TUNED for g in (.1, .2, .4)]
CASES += [("margins", "dcbf_delay", m) for m in (.05, .08, .1, .15, .2, .3)]
CASES += [("no_fallback", f, g) for f in ("robust_sampled_data", "sampled_data_delay") for g in (.1, .2, .4)]
CASES += [("ablation", e, None) for e in ELEMENTS]


def build(case, rate, bounds):
    test, name, value = case
    if test == "margins": return DelayCompensatedDCBF(margin=value, **bounds)
    if test == "ablation": return Ablated(name, **bounds)
    options = dict(horizon=25 if rate == 50 else 15) if name == "predictive" else {}
    return filters.make(name, bounds, value, use_fallback=test != "no_fallback", **options)


def job(a):
    case, rate, v_max, seed = a
    return run_drive(lambda bounds: build(case, rate, bounds), rate, v_max, seed)


if __name__ == "__main__":
    args = arguments(__doc__, test=dict(nargs="*", choices=("filters", "margins", "no_fallback", "ablation"), help="subset of the tests"),
                     seeds=dict(type=int, default=len(SEEDS), help="seeds of 200 episodes per drive (paper: 10)"))
    rows = []
    for case in [c for c in CASES if not args.test or c[0] in args.test]:
        out = run_all([(case, r, v, s) for r in RATES for v in SPEEDS for s in range(args.seeds)], args.workers, job)
        for r in RATES:
            for v in SPEEDS:
                X = [x for x in out if (x["rate"], x["v_max"]) == (r, v)]
                total = {k: sum(x[k] for x in X) for k in ("episodes", "unsafe", "broken", "infeasible", "samples")}
                rows.append(dict(test=case[0], filter=case[1], parameter=case[2], rate=r, v_max=v, **total, depth_mm=round(1e3 * max(0., max(x["depth"] for x in X)), 1)))
        print(*case, "unsafe episodes", sum(x["unsafe"] for x in out), "of", sum(x["episodes"] for x in out), flush=True)
    save("worst_case", rows)
