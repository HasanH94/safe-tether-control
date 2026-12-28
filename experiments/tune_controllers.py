"""Tune the PID, the PI-LSTM with shadow errors and the PI-LSTM with projection for every condition.

All are tuned behind the proposed filter with one rule: the smallest sum of the IAE of both requests on three development seeds.
The results are stored in results/new/gains.json; the gains used in the paper are in results/paper/gains.json.
"""
from itertools import product

from common import CONDITION_OPTION, DEV_SEEDS, arguments, conditions, run_all, save

K, RATIO = (50, 100, 200, 400, 700, 1000, 1400), (.5, 1, 2, 4)
GRIDS = dict(pid=[dict(kp=a * k * 1., ki=i, kd=k) for k, a, i in product(K, RATIO, (0, 100, 1000))],
             shadow=[dict(alpha=a, k1=k, k2=q) for k, a, q in product(K, RATIO, (0, 5))],
             projection=[dict(alpha=a, k1=k, k2=q) for k, a, q in product(K, RATIO, (0, 5))])


def cost(runs):
    return sum(r["iae"] if r["iae"] == r["iae"] else 1e3 for r in runs) / 3 + 1e3 * sum(r["broken"] for r in runs) / 3


def tune(controller, cond, workers):
    grid = GRIDS[controller]
    jobs = [dict(controller=controller, gains=g, cond=cond, request=q, seed=s) for g in grid for q in ("safe", "unsafe") for s in DEV_SEEDS[:3]]
    runs = run_all(jobs, workers)
    return min(((cost(runs[6 * i:6 * i + 6]), i) for i in range(len(grid))))[1]


if __name__ == "__main__":
    args = arguments(__doc__, conditions=CONDITION_OPTION)
    gains = {}
    for cond in conditions(args.conditions):
        gains[cond.name] = {c: GRIDS[c][tune(c, cond, args.workers)] for c in GRIDS}
        print(cond.name, gains[cond.name], flush=True)
    save("gains", gains)
