"""UAV with quadcopter dynamics: the cable pulls the UAV, and Dryden turbulence disturbs it (0, 15, 30, 45 kn), nominal condition.

PI-LSTM behind every safety layer; four winds, five plants, five seeds. Decay rates: those of the main comparison.
"""
from common import TEST_SEEDS, arguments, load, mean, run_all, save

from safe_tether.condition import PLANTS
from safe_tether.filters import NAMES

WINDS = (0, 15, 30, 45)

if __name__ == "__main__":
    args = arguments(__doc__)
    gains, rows = load("gains")["50 Hz x1"], []
    rate = {r["filter"]: r["gamma_Ts"] for r in load("comparison") if r["controller"] == "pi_lstm" and r["condition"] == "50 Hz x1"}
    for f in NAMES:
        jobs = [dict(controller="original" if f == "none" else "shadow", gains=gains["shadow"], filter=f, gamma_Ts=rate[f], plant=p, seed=s, wind=w)
                for w in WINDS for p in PLANTS for s in TEST_SEEDS]
        R = run_all(jobs, args.workers)
        rows.append(dict(filter=f, unsafe_runs=sum(r["unsafe"] for r in R), broken=sum(r["broken"] for r in R), infeasible=sum(r["infeasible"] for r in R),
                         depth_mm=round(1e3 * max(r["depth"] for r in R), 1), s_min=round(min(r["s_min"] for r in R), 3), s_max=round(max(r["s_max"] for r in R), 3),
                         iae_unsafe=mean([r["iae"] for r, j in zip(R, jobs) if j["plant"] == "nominal"])))
        print(rows[-1], flush=True)
    save("quadcopter", rows)
