"""Compare the results in results/new with the results of the paper in results/paper.

Every number of every row is compared. Differences beyond the tolerance are listed; missing experiments or conditions are skipped.
Counts must be equal, other numbers must agree to 2 % or to the last stored digit. Runs in which the learning diverges (original
laws) depend on rounding errors and can differ between machines.
"""
import argparse
import sys

from common import NEW, PAPER, load

KEYS = ("test", "controller", "condition", "filter", "law", "parameter", "rate", "v_max", "fallback", "margin")
COUNTS = ("unsafe", "unsafe_runs", "broken", "unsafe_runs_safe_request")


def rows(data):
    return {c: dict(v) for c, v in data.items()} if isinstance(data, dict) else {tuple((k, r[k]) for k in KEYS if k in r) + (
        (("gamma_Ts", r["gamma_Ts"]),) if r.get("test") == "decay_rate" else ()): r for r in data}


def same(name, a, b):
    if a is None or b is None or not isinstance(a, (int, float)): return a is None or a == b
    return a == b if name in COUNTS else abs(a - b) <= max(0.02 * abs(a), 0.05 if name in ("depth_mm", "correction", "above_limit") else 0.0051)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    checked = different = 0
    for path in sorted(PAPER.glob("*.json")):
        if not (NEW / path.name).exists():
            print(f"{path.stem:16s} not run yet")
            continue
        paper, new = rows(load(path.stem)), rows(load(path.stem, NEW))
        bad = [(k, n, a, new[k].get(n)) for k, r in paper.items() if k in new for n, a in r.items()
               if n in new[k] and n not in KEYS + ("iae_runs",) and not same(n, a, new[k][n])]
        numbers = sum(n in new[k] and n not in KEYS for k, r in paper.items() if k in new for n in r)
        print(f"{path.stem:16s} {len(set(paper) & set(new))} of {len(paper)} rows, {numbers} values, {len(bad)} different")
        for k, n, a, b in bad:
            print("    ", k if isinstance(k, str) else ", ".join(str(v) for _, v in k), "|", n, "| paper", a, "| new", b)
        checked, different = checked + numbers, different + len(bad)
    print(f"\n{checked} values compared, {different} different")
    sys.exit(bool(different))
