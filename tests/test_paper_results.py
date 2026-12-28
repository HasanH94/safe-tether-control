"""Fast checks (about one minute): pytest, from the root of the repository."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from safe_tether import filters  # noqa: E402
from safe_tether.condition import CONDITIONS, NOMINAL  # noqa: E402
from safe_tether.filters import ProposedFilter  # noqa: E402
from safe_tether.guarantee import check  # noqa: E402
from safe_tether.metrics import evaluate  # noqa: E402
from safe_tether.simulate import simulate  # noqa: E402
from safe_tether.worst_case import drive_bounds, run_drive  # noqa: E402

GAINS = json.loads((ROOT / "results/paper/gains.json").read_text())
SAFE = ("dcbf_delay_margin", "robust_sampled_data", "sampled_data_delay", "proposed")       # safe in all runs with the PI-LSTM
ROWS = [r for r in json.loads((ROOT / "results/paper/comparison.json").read_text()) if r["controller"] == "pi_lstm" and r["filter"] in SAFE]


@pytest.mark.parametrize("row", [r for r in ROWS if r["condition"] in ("10 Hz x1", "10 Hz x3", "50 Hz x3")],
                         ids=lambda r: f"{r['condition']} {r['filter']}")
def test_tracking_error_of_the_paper(row):
    cond = next(c for c in CONDITIONS if c.name == row["condition"])
    r = evaluate(simulate("shadow", GAINS[cond.name]["shadow"], row["filter"], row["gamma_Ts"], cond))
    assert r["iae"] == pytest.approx(row["iae_runs"][0], abs=1e-3)
    assert not r["unsafe"]


def test_cable_breaks_without_safety_layer():
    r = evaluate(simulate("original", GAINS["50 Hz x1"]["shadow"], "none", cond=NOMINAL))
    assert r["broken"]


def test_limited_request_does_not_replace_the_safety_layer():
    r = evaluate(simulate("pid", GAINS["50 Hz x1"]["pid"], "none", cond=NOMINAL, request="limited"), "limited")
    assert r["unsafe"]


def test_proposed_filter_is_safe_for_worst_case_disturbances():
    r = run_drive(lambda b: ProposedFilter(**b), rate=25, v_max=2.5, seed=0, episodes=20)
    assert r["unsafe"] == 0


def test_guarantee_of_the_nominal_drive():
    r = check(ProposedFilter(**drive_bounds(50, 1.25)), 0.47)
    assert (round(r["left"], 2), round(r["right"], 2), r["holds"]) == (0.78, 0.21, True)


@pytest.mark.parametrize("name", [n for n in filters.NAMES if n != "none"])
def test_filters_respect_the_motor_limit(name):
    rng, b = np.random.default_rng(0), drive_bounds(50, 1.25)
    f = filters.make(name, b, 0.2)
    for _ in range(200):
        d = rng.uniform(5, 25)
        u = f(rng.uniform(-440, 440), d + rng.uniform(0, 3.3), rng.uniform(-1.2, 1.2), rng.uniform(-440, 440), d, rng.uniform(-.4, .4)).u
        assert abs(u) <= b["u_bar"] + 1e-9
