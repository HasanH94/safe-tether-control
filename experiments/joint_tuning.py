"""Fairness check: tune the controller gains and the decay rate jointly behind the filter of Singletary et al.

Same gain grids and rule as tune_controllers.py, with five times as many candidates; the number of unsafe runs counts first.
"""
import numpy as np
from common import CONDITION_OPTION, DEV_SEEDS, LAW, arguments, conditions, run_all, save, summarise, test_jobs
from compare_filters import DECAY_RATES
from tune_controllers import GRIDS

if __name__ == "__main__":
    args = arguments(__doc__, conditions=CONDITION_OPTION)
    rows = []
    for controller, law in LAW.items():
        for cond in conditions(args.conditions):
            sets = [dict(controller=law, gains=p, filter="sampled_data_delay", gamma_Ts=g, cond=cond) for p in GRIDS[law] for g in DECAY_RATES]
            runs = run_all([dict(c, request=q, seed=s) for c in sets for q in ("safe", "unsafe") for s in DEV_SEEDS[:3]], args.workers)
            cost = []
            for i in range(len(sets)):
                r = runs[6 * i:6 * i + 6]
                iae = np.nanmean([x["iae"] for x in r[:3]]) + np.nanmean([x["iae"] for x in r[3:]])
                failed = any(np.isnan(x["depth"]) for x in r)
                cost.append((sum(x["unsafe"] for x in r) + 6 * failed, iae if np.isfinite(iae) else 1e9, i))
            best = sets[min(cost)[2]]
            result = summarise(run_all(test_jobs(**best), args.workers))
            rows.append(dict(controller=controller, condition=cond.name, gains=best["gains"], gamma_Ts=best["gamma_Ts"], **result))
            print(rows[-1], flush=True)
    save("joint_tuning", rows)
