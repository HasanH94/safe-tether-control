"""Learning behind the proposed filter.

laws         six ways of handling the correction of the filter, same feedback gains, nominal condition
load_change  at t = 30 s, the inertia changes from 40 to 48 kg and a friction of 30 N appears; safe request, no retuning
model        what the network learns with the continuous-time winch model and the aggressive mission
"""
import numpy as np
from common import TEST_SEEDS, arguments, load, run_all, save

from safe_tether import continuous
from safe_tether.controllers import LAWS
from safe_tether.metrics import evaluate
from safe_tether.simulate import simulate


def law(j):
    return evaluate(simulate(controller=j[0], seed=j[1]))


def load_change(j):
    controller, gains, seed = j
    R = simulate(controller, gains, request="safe", seed=seed, load_change=dict(t=30.0, m=48.0, friction=30.0), filter_options=dict(m_hi=48., f_bar=32.))
    e, t = np.abs(R["L"] - R["request"]), R["t"]
    return dict(before=float(1e3 * e[(t > 5) & (t < 30)].mean()), after=float(1e3 * e[t >= 30].mean()), s_min=float(R["slack"].min()), s_max=float(R["slack"].max()))


def model(j):
    R = continuous.simulate(*j)
    t, late = R["t"], (R["t"] >= 41) & (R["t"] < 60)
    asked = np.any([(t >= a) & (t <= d) for a, _, _, d, _ in continuous.WINDOWS], axis=0)
    early = (t >= 10) & (t < 25)              # after the climb and before the first unsafe request
    load_error, inertia_error = np.abs(R["load"] - R["true_load"]), np.abs(R["inertia"] - continuous.MASS)
    return dict(load_error_before=np.median(load_error[early]), inertia_error_before=np.median(inertia_error[early]), load_error=np.median(load_error[late]),
                inertia_error=np.median(inertia_error[late]), correction=np.median(np.abs(R["u"] - R["u_n"])[asked]))


if __name__ == "__main__":
    args = arguments(__doc__)
    gains, rows = load("gains")["50 Hz x1"], []

    def report(test, name, **values):
        rows.append(dict(test=test, law=name, **{k: round(float(v), 4) for k, v in values.items()}))
        print(rows[-1], flush=True)

    R = run_all([(n, s) for n in LAWS for s in TEST_SEEDS], args.workers, law)
    for i, n in enumerate(LAWS):
        r = R[5 * i:5 * i + 5]
        report("laws", n, unsafe_runs=sum(x["unsafe"] for x in r), iae=np.mean([x["iae"] for x in r]), settling=np.median([t for x in r for t in x["settling"]]),
               correction=np.nanmean([x["correction"] for x in r]), above_limit=np.mean([x["above_limit"] for x in r]))
    names = ("pid", "shadow", "projection")
    R = run_all([(n, gains[n], s) for n in names for s in range(10)], args.workers, load_change)
    for i, n in enumerate(names):
        r = R[10 * i:10 * i + 10]
        report("load_change", n, error_before_mm=np.mean([x["before"] for x in r]), error_after_mm=np.mean([x["after"] for x in r]),
               s_min=min(x["s_min"] for x in r), s_max=max(x["s_max"] for x in r))
    names = ("original", "projection", "frozen", "shadow")
    R = run_all([(n, s) for n in names for s in TEST_SEEDS], args.workers, model)
    for i, n in enumerate(names):
        report("model", n, **{k: np.mean([x[k] for x in R[5 * i:5 * i + 5]]) for k in R[0]})
    save("learning", rows)
