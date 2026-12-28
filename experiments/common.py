"""Shared by the experiment scripts: parallel runs, summaries, and the files in results/."""
import argparse
import json
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")            # one core per simulation; set before numpy is imported
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from safe_tether.condition import CONDITIONS, PLANTS  # noqa: E402
from safe_tether.metrics import evaluate  # noqa: E402
from safe_tether.simulate import Diverged, simulate  # noqa: E402

PAPER, NEW = ROOT / "results" / "paper", ROOT / "results" / "new"
TEST_SEEDS, DEV_SEEDS = range(5), range(100, 105)        # results use the test seeds, all tuning uses the development seeds
FAILED = dict(unsafe=True, broken=False, depth=np.nan, s_min=np.nan, s_max=np.nan, iae=np.nan, counted=np.nan, infeasible=0,
              settling=[], correction=np.nan, above_limit=np.nan, uav_accel=np.nan)
LAW = {"pi_lstm": "shadow", "pid": "pid"}                # controllers of the filter comparison


def arguments(text, **extra):
    p = argparse.ArgumentParser(description=text, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2), help="parallel simulations")
    for name, options in extra.items():
        p.add_argument(f"--{name}", **options)
    return p.parse_args()


def conditions(names):
    """Conditions selected on the command line, e.g. --conditions "50 Hz x1" "10 Hz x3"; all ten by default."""
    chosen = [c for c in CONDITIONS if not names or c.name in names]
    if names and len(chosen) != len(names):
        sys.exit("unknown condition; choose from: " + ", ".join(repr(c.name) for c in CONDITIONS))
    return chosen


CONDITION_OPTION = dict(nargs="*", help='subset of the conditions, e.g. "50 Hz x1"')


def run(job):
    """Simulate one job (keyword arguments of simulate) and return its metrics; a diverged run counts as unsafe."""
    warnings.filterwarnings("ignore")
    try:
        return evaluate(simulate(**job), job.get("request", "unsafe"))
    except (Diverged, OverflowError, FloatingPointError):
        return dict(FAILED)


def run_all(jobs, workers, function=run):
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, jobs, chunksize=max(1, min(8, len(jobs) // (4 * workers)))))


def test_jobs(**job):
    """Unsafe request on five plants and safe request on the nominal plant, five seeds each."""
    return ([dict(job, request="unsafe", plant=p, seed=s) for p in PLANTS for s in TEST_SEEDS]
            + [dict(job, request="safe", plant="nominal", seed=s) for s in TEST_SEEDS])


def mean(values):
    values = [v for v in values if np.isfinite(v)]
    return round(float(np.mean(values)), 4) if values else None


def summarise(runs):
    """Summary of the 30 runs of test_jobs. The errors and the correction use the nominal plant."""
    unsafe, nominal, safe = runs[:25], runs[:5], runs[25:]
    depths = [r["depth"] for r in unsafe if np.isfinite(r["depth"])]
    return dict(unsafe_runs=sum(r["unsafe"] for r in unsafe), broken=sum(r["broken"] for r in unsafe),
                depth_mm=round(1e3 * max(depths), 1) if depths else None, infeasible=sum(r["infeasible"] for r in unsafe),
                iae_unsafe=mean([r["iae"] for r in nominal]), iae_runs=[round(r["iae"], 4) for r in nominal],
                correction=mean([r["correction"] for r in nominal]), above_limit=mean([r["above_limit"] for r in nominal]),
                settling=mean([np.median(r["settling"]) if r["settling"] else np.nan for r in nominal]),
                unsafe_runs_safe_request=sum(r["unsafe"] for r in safe), iae_safe=mean([r["iae"] for r in safe]))


def load(name, folder=PAPER):
    return json.loads((folder / f"{name}.json").read_text())


def save(name, data):
    NEW.mkdir(parents=True, exist_ok=True)
    write(NEW / f"{name}.json", data)
    print("saved", (NEW / f"{name}.json").relative_to(ROOT))


def write(path, data):
    """JSON with one row per line."""
    if isinstance(data, list):
        text = "[\n" + ",\n".join(json.dumps(r) for r in data) + "\n]\n"
    else:
        text = "{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in data.items()) + "\n}\n"
    path.write_text(text)
