"""Can a safe request replace the safety layer?

The unsafe request is limited to the safe band, with a margin at both limits, and no safety layer is used. The PI-LSTM uses the
projection of the weights, because its learning diverges without it.
"""
from common import CONDITION_OPTION, TEST_SEEDS, PLANTS, arguments, conditions, load, run_all, save

MARGINS = (0.0, .1, .2, .3, .5)               # [m]

if __name__ == "__main__":
    args = arguments(__doc__, conditions=CONDITION_OPTION)
    gains, rows = load("gains"), []
    for law in ("projection", "pid"):
        for cond in conditions(args.conditions):
            runs = run_all([dict(controller=law, gains=gains[cond.name][law], filter="none", cond=cond, request="limited", margin=m, plant=p, seed=s)
                            for m in MARGINS for p in PLANTS for s in TEST_SEEDS], args.workers)
            for i, m in enumerate(MARGINS):
                r = runs[25 * i:25 * i + 25]
                rows.append(dict(law=law, condition=cond.name, margin=m, unsafe_runs=sum(x["unsafe"] for x in r), broken=sum(x["broken"] for x in r),
                                 depth_mm=round(1e3 * max(x["depth"] for x in r), 1)))
                print(rows[-1], flush=True)
    for law in ("projection", "pid"):
        print(law, {m: sum(r["unsafe_runs"] for r in rows if (r["law"], r["margin"]) == (law, m)) for m in MARGINS}, "unsafe runs for each margin")
    save("limited_request", rows)
