"""Filter feasibility: how much does the safety of a filter depend on its fallback?

fallback    the three closest filters with their fallback, and without it (at an infeasible sample, the drive then receives the
            command of the controller, limited to the motor force)
decay_rate  infeasible samples of the filter of Singletary et al. for five fixed decay rates
"""
from common import CONDITION_OPTION, LAW, arguments, conditions, load, run_all, save, test_jobs

if __name__ == "__main__":
    args = arguments(__doc__, conditions=CONDITION_OPTION)
    gains, rows = load("gains"), []
    rate = {(r["controller"], r["condition"], r["filter"]): r["gamma_Ts"] for r in load("comparison")}
    for controller, law in LAW.items():
        for cond in conditions(args.conditions):
            cases = [("fallback", f, rate[controller, cond.name, f], on) for on in (True, False)
                     for f in ("robust_sampled_data", "sampled_data_delay", "proposed")]
            cases += [("decay_rate", "sampled_data_delay", g, True) for g in (.04, .1, .2, .4, .8)]
            runs = run_all([j for _, f, g, on in cases for j in test_jobs(
                cond=cond, controller=law, gains=gains[cond.name][law], filter=f, gamma_Ts=g, filter_options=dict(use_fallback=on))[:25]], args.workers)
            for i, (test, f, g, on) in enumerate(cases):
                r = runs[25 * i:25 * i + 25]
                rows.append(dict(test=test, controller=controller, condition=cond.name, filter=f, gamma_Ts=g, fallback=on,
                                 unsafe_runs=sum(x["unsafe"] for x in r), broken=sum(x["broken"] for x in r), infeasible=sum(x["infeasible"] for x in r)))
                print(rows[-1], flush=True)
    save("feasibility", rows)
