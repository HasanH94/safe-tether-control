# Safe learning-based tether control

Simulation code for the paper *Learning-Based Tether Control with Guaranteed Safety for an Autonomous Aerial-Ground Inspection Robot*
(H. Hammoud, A. Tayyar, A. Selim, Z. Xu).

A winch on a ground vehicle controls the length of the cable that supplies a UAV. A learning controller (PI-LSTM) adapts online, and a
safety filter keeps the slack of the cable between 0.3 and 3 m for any command of the network. The repository contains the proposed
filter, seven filters for comparison, the controllers, the digital twin, and the scripts for every experiment of the paper.

![Inspection mission without and with the safety layer](docs/mission.gif)

*The same mission of the digital twin with the learning controller, six times faster than real time. Without the safety layer, the cable
becomes too loose, then taut, and breaks. With it, the slack stays in the safe band. Positions and cable length come from the simulation;
the vehicles are drawn as symbols.*

## Method

![Control architecture](docs/architecture.png)

The safety layer changes a command only if it would make the cable unsafe, for the worst case of the delay, the measurement noise, the
disturbances and the force limit. The shadow states keep its corrections out of the learning.

## Installation

Python 3.12 or newer.

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest                         # ten seconds: compares single runs with the paper
```

## Example

```python
from safe_tether.simulate import simulate
from safe_tether.metrics import evaluate

run = simulate(controller="shadow", filter="proposed", request="unsafe", seed=0)
print(evaluate(run))           # unsafe: False
run = simulate(controller="original", filter="none", request="unsafe", seed=0)
print(run["broken"])           # time at which the cable breaks [s]
```

## Safety filters

All filters have the same interface, `filter(u, L, v, F, d, dd) -> (force, feasible)`, and receive the same measurements.

| Name | Method | Source |
|---|---|---|
| `proposed` | sampled-data filter with delay, noise, plant uncertainty and a proven braking fallback | this paper |
| `dcbf` | discrete-time CBF, nominal model | [Agrawal and Sreenath, RSS 2017](https://doi.org/10.15607/RSS.2017.XIII.073) |
| `dcbf_delay`, `dcbf_delay_margin` | the same with delay compensation, without and with a margin of 5 cm | variant of the above |
| `predictive` | predictive safety filter | [Wabersich and Zeilinger, Automatica 2021](https://doi.org/10.1016/j.automatica.2021.109597) |
| `measurement_robust` | measurement-robust CBF | [Cosner et al., IROS 2021](https://doi.org/10.1109/IROS51168.2021.9636584) |
| `input_delay` | CBF for input delay with a bounded prediction error | [Molnar et al., IEEE TCST 2023](https://doi.org/10.1109/TCST.2022.3227451) |
| `robust_sampled_data` | robust sampled-data CBF | [Oruganti et al., IEEE L-CSS 2024](https://doi.org/10.1109/LCSYS.2023.3346311) |
| `sampled_data_delay` | sampled-data CBF with input delay | [Singletary et al., CDC 2020](https://doi.org/10.1109/CDC42340.2020.9304281) |

These are our implementations for the winch, not the code of the original authors. All use the same braking barriers. The published CBF
filters do not define a command for samples at which they are infeasible; the fallback in `filters/published.py` was added by us.

![Unsafe runs of all safety layers](docs/unsafe_runs.png)

*Runs, of 250 per controller, in which the slack leaves the safe band. Numbers in brackets are the references of the paper.*

## Controllers

`shadow` is the proposed safety-aware PI-LSTM. `original`, `projection`, `frozen`, `hedged_learning` and `hedged_reference` are other ways
of handling the correction of the filter, and `pid` is the tuned reference. The network follows
[Hart et al., IEEE L-CSS 2024](https://doi.org/10.1109/LCSYS.2023.3347485).

## Experiments

| Script in `experiments/` | Paper | Content |
|---|---|---|
| `tune_controllers.py` | Sec. 6.1 | gains of all controllers for every condition |
| `compare_filters.py` | Secs. 6.2, 6.3, 6.7, Figs. 5, 7 | ten safety layers, two controllers, ten conditions |
| `limited_request.py` | Sec. 6.2 | request limited to the safe band, without a safety layer |
| `feasibility.py` | Fig. 8 | infeasible samples, and safety without the fallback |
| `joint_tuning.py` | Sec. 6.3 | gains and decay rate tuned behind the filter of Singletary et al. |
| `worst_case.py` | Sec. 6.4, Fig. 9 | worst-case disturbances on sixteen drives, and the ablation study |
| `quadcopter.py` | Sec. 6.6 | UAV with quadcopter dynamics, cable coupling and turbulence |
| `learning.py` | Secs. 6.7, 6.8, Fig. 11 | learning laws, changed load, learned model |
| `check_theory.py` | Theorem 1 | condition of the guarantee, and a numerical test of the lemmas |
| `make_figures.py` | Figs. 4-11 | figures and tables from the stored results |
| `make_animation.py` | - | animation at the top of this page |

The paper gives the main values in its text and figures. The complete values for each condition are in `figures/tables.md` and
`results/paper/`.

To reproduce a part of the results and compare every number with the paper:

```
python experiments/compare_filters.py --conditions "10 Hz x3"     # the fastest condition
python experiments/check_against_paper.py
```

Without `--conditions`, a script runs all ten conditions. The complete study takes several hours on 32 cores; `--workers` limits the
number of parallel simulations. New results are stored in `results/new/`, and the results of the paper are in `results/paper/`. Each
script uses the gains and decay rates of the paper, so the scripts can run in any order.

The simulations are deterministic for a given seed. The exceptions are the runs with the `original` learning laws: the learning diverges
there, so rounding errors grow and the last digits can differ between machines. The runs with the PI-LSTM and no filter also use the
original laws, because there is no correction to handle.

## Structure

```
safe_tether/      condition.py (constants, conditions, plants)   mission.py   plant.py   uav.py   simulate.py   metrics.py
                  networks.py   controllers.py   guarantee.py   worst_case.py   continuous.py (learned-model experiment)
  filters/        base.py   proposed.py   dcbf.py   published.py   predictive.py
experiments/      scripts of the table above
data/             recorded mission of the digital twin, sampled at 50, 25 and 10 Hz
results/paper/    results of the paper
figures/, docs/   figures of the paper, images of this page
tests/            fast checks
```

The winch model, the recorded mission and the quadcopter model come from the digital twin of
[Selim et al., ICMEW 2026](https://doi.org/10.1109/ICMEW69720.2026.11720772). The original simulation updates the cable length before it
limits the drum speed; here, the limited speed moves the cable.
