"""Main comparison: ten safety layers behind the PI-LSTM and behind the tuned PID, in ten operating conditions.

For every condition, the decay rate of the four published CBF filters is first selected from five values on five development
seeds (fewest unsafe runs, then smallest error). Each safety layer then runs on five plants with five test seeds (unsafe request)
and on the nominal plant with the safe request. "original" and "projection" are the other learning laws behind the proposed filter.
Without a safety layer, the PI-LSTM uses the original learning law, because there is no correction to handle.
"""
import numpy as np
from common import CONDITION_OPTION, DEV_SEEDS, LAW, arguments, conditions, load, run_all, save, summarise, test_jobs

from safe_tether.filters import NAMES, TUNED

DECAY_RATES = (.04, .1, .2, .4, .8)           # gamma * Ts


def select_decay_rates(controller, gains, cond, workers):
    jobs = [dict(controller=LAW[controller], gains=gains, filter=f, gamma_Ts=g, cond=cond, request=q, seed=s)
            for f in TUNED for g in DECAY_RATES for q in ("unsafe", "safe") for s in DEV_SEEDS]
    runs, best = run_all(jobs, workers), {}
    for i, f in enumerate(TUNED):
        cost = []
        for j, g in enumerate(DECAY_RATES):
            r = runs[(5 * i + j) * 10:(5 * i + j + 1) * 10]
            cost.append((sum(x["unsafe"] for x in r), float(np.nanmean([x["iae"] for x in r])), g))
        best[f] = min(cost)[2]
    return best


if __name__ == "__main__":
    args = arguments(__doc__, conditions=CONDITION_OPTION)
    all_gains, rows = load("gains"), []
    for controller in LAW:
        for cond in conditions(args.conditions):
            gains = all_gains[cond.name]
            own = gains["pid" if controller == "pid" else "shadow"]
            rate = select_decay_rates(controller, own, cond, args.workers)
            cases = [(f, dict(controller="original" if f == "none" and controller == "pi_lstm" else LAW[controller], gains=own, filter=f,
                              gamma_Ts=rate.get(f))) for f in NAMES]
            if controller == "pi_lstm":
                cases += [(law, dict(controller=law, gains=gains["projection"], filter="proposed")) for law in ("original", "projection")]
            runs = run_all([j for _, c in cases for j in test_jobs(cond=cond, **c)], args.workers)
            for i, (name, c) in enumerate(cases):
                law = name in ("original", "projection")
                rows.append(dict(controller=f"pi_lstm_{name}" if law else controller, condition=cond.name, filter="proposed" if law else name,
                                 gamma_Ts=c.get("gamma_Ts"), **summarise(runs[30 * i:30 * i + 30])))
                print("{controller:20s} {condition:14s} {filter:20s} unsafe {unsafe_runs:2d}/25  IAE {iae_unsafe}  infeasible {infeasible}".format(**rows[-1]), flush=True)
    save("comparison", rows)
