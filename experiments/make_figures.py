"""Figures and tables of the paper from results/paper (default) or results/new. Output: figures/*.pdf and figures/tables.md.

The figures of single missions (slack, limits, correction, learned model) are simulated on the fly, which takes a few minutes.
"""
import matplotlib
import numpy as np
from common import CONDITIONS, NEW, PAPER, ROOT, arguments, load, run_all

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from safe_tether import continuous  # noqa: E402
from safe_tether.condition import S_MAX, S_MIN, T_BREAK  # noqa: E402
from safe_tether.filters import NAMES  # noqa: E402
from safe_tether.simulate import simulate  # noqa: E402

BLUE, GREEN, ORANGE, PURPLE, GRAY, RED, INK = "#2a78d6", "#1baf7a", "#eb6834", "#4a3aa7", "#8c8c8c", "#c62828", "#1a1a1a"
BAND, BLOCKED, PALE = "#e6f4ea", "#fbeeee", "#d9776b"
OUT = ROOT / "figures"
plt.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8.5, "axes.titlesize": 8.5, "axes.edgecolor": "#9a9a9a",
    "axes.linewidth": .6, "xtick.color": "#555555", "ytick.color": "#555555", "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": .5,
    "axes.axisbelow": True, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print("figures/" + name + ".pdf", flush=True)


def bars(ax, labels, series, text=str, bold=None):
    """Horizontal bars; series: list of (values, colours, label)."""
    y, w = np.arange(len(labels))[::-1], .72 / len(series)
    for i, (values, color, label) in enumerate(series):
        yy = y + (len(series) - 1 - 2 * i) * w / 2
        ax.barh(yy, values, height=.92 * w, color=color, label=label)
        for a, v in zip(yy, values):
            ax.text(v + .015 * max(max(s[0]) for s in series), a, text(v), va="center_baseline", fontsize=6.8)
    ax.set_yticks(y, labels, fontsize=7.8)
    if bold is not None: ax.get_yticklabels()[bold].set_fontweight("bold")
    ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.15 * max(max(s[0]) for s in series))


def mission(job):
    return simulate(**job)


def nominal_runs(workers):
    g = load("gains")["50 Hz x1"]
    cases = dict(none=("original", "shadow", "none"), shadow=("shadow", "shadow", "proposed"), original=("original", "projection", "proposed"),
                 projection=("projection", "projection", "proposed"), pid=("pid", "pid", "proposed"))
    jobs = [dict(controller=c, gains=g[k], filter=f, seed=s) for c, k, f in cases.values() for s in range(5)]
    R = run_all(jobs, workers, mission)
    return {n: R[5 * i:5 * i + 5] for i, n in enumerate(cases)}


def slack(runs):
    fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.2), sharex=True, height_ratios=[1.75, 1])
    a.axhspan(S_MIN, S_MAX, color=BAND, lw=0)
    for n, label, c in (("none", "PI-LSTM, no safety layer", RED), ("shadow", "PI-LSTM, proposed safety layer", BLUE)):
        R = runs[n][0]
        a.plot(R["t"], R["slack"], color=c, lw=1.2, label=label)
        b.plot(R["t"], R["T"], color=c, lw=1.1)
        if R["broken"] is not None:
            a.plot(R["broken"], R["slack"][-1], "X", color=c, ms=7, mec="white")
            b.plot(R["broken"], T_BREAK, "X", color=c, ms=7, mec="white")
            b.annotate("cable breaks", (R["broken"], T_BREAK), xytext=(-6, -10), textcoords="offset points", ha="right", fontsize=7.8)
    a.plot(R["t"], R["request"] - R["d"], color=INK, lw=.9, ls=":", label="requested")
    b.axhline(T_BREAK, color=INK, lw=.6, ls=":")
    a.text(99, 2.9, "safe band", fontsize=7.8, color="#2e7d32", va="top", ha="right")
    a.set(ylabel="slack [m]", xlim=(0, 100))
    b.set(ylabel="tension [N]", xlabel="time [s]", ylim=(0, 235))
    fig.align_ylabels()
    fig.tight_layout(rect=(0, .115, 1, 1), h_pad=.5)
    fig.legend(*a.get_legend_handles_labels(), ncol=2, fontsize=7.6, loc="lower center")
    save(fig, "slack")


def unsafe_runs(comparison):
    total = lambda c, f: sum(r["unsafe_runs"] for r in comparison if (r["controller"], r["filter"]) == (c, f))
    order = ["none", "dcbf", "predictive", "dcbf_delay", "measurement_robust", "input_delay", "dcbf_delay_margin", "robust_sampled_data", "sampled_data_delay", "proposed"]
    fig, a = plt.subplots(figsize=(3.4, 2.9))
    bars(a, [NAMES[f] for f in order], [([total(c, f) for f in order], k, n) for c, k, n in (("pi_lstm", BLUE, "PI-LSTM"), ("pid", GRAY, "tuned PID"))], bold=-1)
    a.set_xlabel("runs outside the safe band, of %d" % (25 * len({r["condition"] for r in comparison})))
    a.legend(fontsize=7.8, loc="lower right")
    fig.tight_layout(pad=.3)
    save(fig, "unsafe_runs")


def limits(comparison, workers):
    show = (("dcbf", RED, .8), ("sampled_data_delay", ORANGE, 1.0), ("proposed", BLUE, 1.3))
    rate = {(r["condition"], r["filter"]): r["gamma_Ts"] for r in comparison if r["controller"] == "pi_lstm"}
    conds, g = [c for hz in (50, 25, 10) for c in CONDITIONS if (c.rate, c.speed, c.gust) == (hz, 1, 1)], load("gains")
    R = run_all([dict(gains=g[c.name]["shadow"], filter=f, gamma_Ts=rate[c.name, f], cond=c) for c in conds for f, *_ in show], workers, mission)
    fig, ax = plt.subplots(2, 3, figsize=(7.0, 3.0))
    for j, c in enumerate(conds):
        for i, (window, y) in enumerate((((36, 64), (2.5, 3.12)), ((82, 100), (.15, 1.75 if c.rate == 10 else .95)))):
            a = ax[i, j]
            a.axhspan(S_MIN, S_MAX, color=BAND, lw=0)
            a.plot(R[3 * j]["t"], R[3 * j]["request"] - R[3 * j]["d"], color=INK, lw=.9, ls=":", label="requested")
            for q, (f, color, w) in enumerate(show):
                a.plot(R[3 * j + q]["t"], R[3 * j + q]["slack"], color=color, lw=w, label=NAMES[f])
            a.axhline((S_MAX, S_MIN)[i], color="#2e7d32", lw=.8)
            a.set(xlim=window, ylim=y)
        ax[0, j].set_title(f"{c.rate} Hz")
        ax[1, j].set_xlabel("time [s]")
    ax[0, 0].set_ylabel("upper limit\nslack [m]")
    ax[1, 0].set_ylabel("lower limit\nslack [m]")
    fig.tight_layout(rect=(0, .07, 1, 1))
    fig.legend(*ax[0, 0].get_legend_handles_labels(), ncol=4, fontsize=8, loc="lower center")
    save(fig, "limits")


def tracking(comparison):
    show = (("dcbf_delay_margin", "#5c5c5c"), ("robust_sampled_data", GREEN), ("sampled_data_delay", ORANGE), ("proposed", BLUE))
    X = {(r["condition"], r["filter"]): r["iae_runs"] for r in comparison if r["controller"] == "pi_lstm" and "iae_runs" in r}
    fig, ax = plt.subplots(3, 4, figsize=(7.0, 3.85))
    for i, hz in enumerate((50, 25, 10)):
        for j, (speed, gust) in enumerate(((1, 1), (2, 1), (3, 1), (1, 5))):
            a, name = ax[i, j], f"{hz} Hz x{speed}" + (" gust x5" if gust == 5 else "")
            if (name, "proposed") not in X:
                a.axis("off")
                continue
            V = [np.array(X[name, f]) for f, _ in show]
            m = np.array([v.mean() for v in V])
            up = np.array([v.max() for v in V]) - m
            a.bar(range(4), m, .72, color=[c for _, c in show], yerr=[m - [v.min() for v in V], up], error_kw=dict(lw=.7, capsize=1.8))
            for x in range(4):
                a.text(x, m[x] + up[x] + .03 * (m + up).max(), f"{m[x]:.2f}", ha="center", fontsize=7.4, fontweight="bold" if x == 3 else "normal")
            a.set(ylim=(0, 1.22 * (m + up).max()), xticks=[])
            a.grid(axis="x", visible=False)
            if hz == 10 and speed > 1: a.set_facecolor("#f3f3f3")
            if j == 0: a.set_ylabel(f"{hz} Hz\nIAE [m s]")
    for a, t in zip(ax[0], ("normal flight speed", "2× flight speed", "3× flight speed", "normal speed, gusts")): a.set_title(t)
    fig.tight_layout()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, c in show] + [plt.Rectangle((0, 0), 1, 1, fc="#f3f3f3", ec="#9a9a9a", lw=.5)]
    fig.legend(handles, [NAMES[f] for f, _ in show] + ["Theorem 1 not applicable"], loc="center", bbox_to_anchor=(.875, .33), fontsize=7.4, handlelength=1)
    save(fig, "tracking")


def feasibility(rows):
    show = (("robust_sampled_data", GREEN), ("sampled_data_delay", ORANGE), ("proposed", BLUE))
    total = lambda f, c, on, k: sum(r[k] for r in rows if (r["test"], r["filter"], r["controller"], r["fallback"]) == ("fallback", f, c, on))
    fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.95), width_ratios=[1.25, 1])
    for a, on, k, label, title in zip(ax, (True, False), ("infeasible", "unsafe_runs"), ("infeasible samples", "unsafe runs, no fallback"), "ab"):
        for i, (f, c) in enumerate(show):
            v = [total(f, n, on, k) for n in ("pi_lstm", "pid")]
            x = np.arange(2) + (i - 1) * .31
            a.bar(x, v, .28, color=c, label=NAMES[f])
            for xx, n in zip(x, v): a.text(xx, n * 1.15 if on else n + 5, n, ha="center", fontsize=5.9)
        a.set_xticks(range(2), ["PI-LSTM", "tuned PID"])
        a.set_ylabel(label)
        a.set_title(f"({title})", loc="left", fontweight="bold")
        a.grid(axis="x", visible=False)
    ax[0].set(yscale="log", ylim=(1, 1.5e5))
    fig.tight_layout(rect=(0, .09, 1, 1), pad=.3)
    fig.legend(*ax[0].get_legend_handles_labels(), ncol=3, fontsize=6.6, loc="lower center", columnspacing=.8, handlelength=1)
    save(fig, "feasibility")


def ablation(rows):
    names = list(dict.fromkeys(r["filter"] for r in rows if r["test"] == "ablation"))
    share = [100 * sum(r["unsafe"] for r in rows if (r["test"], r["filter"]) == ("ablation", n))
             / sum(r["episodes"] for r in rows if (r["test"], r["filter"]) == ("ablation", n)) for n in names]
    fig, a = plt.subplots(figsize=(3.4, 1.95))
    bars(a, ["complete filter" if n == "nothing" else "no " + n for n in names], [(share, [BLUE] + [PALE] * 6, None)], lambda v: f"{v:.1f}" if v else "0", bold=0)
    a.set_xlabel("episodes outside the safe band [%]")
    fig.tight_layout(pad=.3)
    save(fig, "ablation")


def correction(runs):
    show = (("original", "PI-LSTM, original laws", PURPLE), ("projection", "PI-LSTM, projection", ORANGE), ("pid", "tuned PID (reference)", GRAY), ("shadow", "PI-LSTM, safety-aware", BLUE))
    blocked = lambda R: (R["request"] - R["d"] < S_MIN) | (R["request"] - R["d"] > S_MAX)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.35), width_ratios=[2.3, 1])
    t = runs["pid"][0]["t"]
    late = t >= 80
    window = t[late & blocked(runs["pid"][0])]
    a.axvspan(window.min(), window.max(), color=BLOCKED, lw=0)
    for n, label, c in show:
        a.plot(t[late], np.abs(runs[n][0]["u_n"][late]) / 1e3, color=c, lw=1.0, label=label)
    a.axhline(.44, color=INK, lw=.8, ls="--")
    a.text(99.8, .4, "motor force limit", fontsize=7.5, va="top", ha="right")
    a.text(.985, .96, "request blocked by the safety layer", transform=a.transAxes, fontsize=7.5, color="#555555", va="top", ha="right")
    a.set_yscale("symlog", linthresh=1)
    a.set(ylim=(0, 400), xlim=(80, 100), xlabel="time [s]", ylabel="requested force [kN]")
    a.set_yticks([0, .5, 1, 10, 100], ["0", "0.5", "1", "10", "100"])
    a.minorticks_off()
    share = [np.mean([100 * np.mean(np.abs(R["u_n"][blocked(R)]) > R["u_bar"]) for R in runs[n]]) for n, *_ in show]
    bars(b, [s.replace(", ", ",\n") for _, s, _ in show], [(share, [c for *_, c in show], None)], lambda v: f"{v:.1f}%")
    b.set_xlabel("blocked time above the limit [%]")
    for x, s in ((a, "(a)"), (b, "(b)")): x.set_title(s, loc="left", fontweight="bold")
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.legend(*a.get_legend_handles_labels(), ncol=4, fontsize=7.8, loc="lower center")
    save(fig, "correction")


def learned_model(workers):
    show = (("original", "original update laws", PURPLE), ("projection", "original laws, projection", ORANGE), ("shadow", "safety-aware (proposed)", BLUE))
    runs = run_all([n for n, *_ in show], workers, continuous.simulate)
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(7.0, 2.35))
    for x in (a, b):
        for w in continuous.WINDOWS: x.axvspan(w[0], w[3], color=BLOCKED, lw=0)
    for R, (_, label, color) in zip(runs, show):
        a.plot(R["t"], R["inertia"], color=color, lw=1.2, label=label)
        b.plot(R["t"], np.abs(R["load"] - R["true_load"]), color=color, lw=1.1)
        c.plot(R["t"], R["L"], color=color, lw=1.3)
    a.axhline(continuous.MASS, color=INK, lw=1, ls="--", label="true value / reference")
    c.plot(R["t"], R["request"], color=INK, lw=1, ls="--")
    c.axvspan(40, 41, color=BLOCKED, lw=0)
    shown = (R["t"] >= 40) & (R["t"] <= 46)
    low, high = R["L"][shown].min(), R["L"][shown].max()
    a.set(xlim=(0, 60), ylim=(-6, 12), ylabel="inertia estimate [kg]")
    b.set(xlim=(0, 60), ylim=(0, 60), ylabel="load estimate error [N]")
    c.set(xlim=(40, 46), ylim=(low - 1, high + 1), ylabel="cable length [m]")
    for x, s in ((a, "(a)"), (b, "(b)"), (c, "(c)")):
        x.set_xlabel("time [s]")
        x.set_title(s, loc="left", fontweight="bold")
    fig.tight_layout(rect=(0, .08, 1, 1))
    fig.legend(*a.get_legend_handles_labels(), ncol=4, fontsize=7.8, loc="lower center")
    save(fig, "learned_model")


def table(title, head, body):
    return "\n".join([f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in body] + ["", ""])


def tables(comparison, folder):
    conds = [c.name for c in CONDITIONS if any(r["condition"] == c.name for r in comparison)]
    X = {(r["controller"], r["filter"], r["condition"]): r for r in comparison}
    text = "# Tables\n\nGenerated by experiments/make_figures.py.\n\n"
    for controller, title in (("pi_lstm", "PI-LSTM"), ("pid", "tuned PID")):
        value = lambda f, k: [X[controller, f, c][k] for c in conds]
        text += table(f"Unsafe runs of 25, {title}", ["safety layer"] + conds + ["total"], [[NAMES[f]] + value(f, "unsafe_runs") + [sum(value(f, "unsafe_runs"))] for f in NAMES])
        safe = [f for f in NAMES if not sum(value(f, "unsafe_runs"))]
        text += table(f"IAE [m s], unsafe request, {title}, layers without an unsafe run", ["safety layer"] + conds + ["mean"],
                      [[NAMES[f]] + [f"{v:.2f}" for v in value(f, "iae_unsafe")] + [f"{np.mean(value(f, 'iae_unsafe')):.2f}"] for f in safe])
    laws = (("pi_lstm_original", "original laws"), ("pi_lstm_projection", "projection"), ("pi_lstm", "safety-aware"), ("pid", "tuned PID"))
    text += table("Controllers behind the proposed filter: IAE safe / IAE unsafe [m s] / median correction [N]", ["condition"] + [n for _, n in laws],
                  [[c] + ["{iae_safe:.2f} / {iae_unsafe:.2f} / ".format(**X[k, "proposed", c]) + ("-" if X[k, "proposed", c]["correction"] is None else f"{X[k, 'proposed', c]['correction']:.0f}")
                          for k, _ in laws] for c in conds])
    for name, title in (("quadcopter", "UAV with quadcopter dynamics"), ("joint_tuning", "Joint tuning behind the filter of Singletary et al.")):
        if (folder / f"{name}.json").exists():
            r = [{k: v for k, v in q.items() if k != "iae_runs"} for q in load(name, folder)]
            text += table(title, list(r[0]), [list(q.values()) for q in r])
    if (folder / "learning.json").exists():
        for test in ("laws", "load_change", "model"):
            r = [{k: v for k, v in q.items() if k != "test"} for q in load("learning", folder) if q["test"] == test]
            text += table("Learning: " + test, list(r[0]), [list(q.values()) for q in r])
    if (folder / "worst_case.json").exists():
        rows = load("worst_case", folder)
        cases = list(dict.fromkeys((r["test"], r["filter"], r["parameter"]) for r in rows))
        body = []
        for c in cases:
            r = [q for q in rows if (q["test"], q["filter"], q["parameter"]) == c]
            share = "-" if r[0]["samples"] is None else f"{100 * sum(q['infeasible'] for q in r) / sum(q['samples'] for q in r):.1f}"
            body.append([c[0], c[1], "" if c[2] is None else c[2], sum(q["unsafe"] for q in r), sum(q["episodes"] for q in r), share])
        text += table("Worst-case disturbances, all drives", ["test", "filter", "decay rate / margin", "unsafe episodes", "episodes", "infeasible samples [%]"], body)
    (OUT / "tables.md").write_text(text)
    print("figures/tables.md")


if __name__ == "__main__":
    args = arguments(__doc__, results=dict(choices=("paper", "new"), default="paper", help="source of the results"))
    folder = dict(paper=PAPER, new=NEW)[args.results]
    OUT.mkdir(exist_ok=True)
    comparison = load("comparison", folder)
    unsafe_runs(comparison)
    tracking(comparison)
    if (folder / "feasibility.json").exists(): feasibility(load("feasibility", folder))
    if (folder / "worst_case.json").exists(): ablation(load("worst_case", folder))
    tables(comparison, folder)
    runs = nominal_runs(args.workers)
    slack(runs)
    correction(runs)
    limits(load("comparison"), args.workers)
    learned_model(args.workers)
