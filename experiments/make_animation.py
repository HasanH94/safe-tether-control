"""Animation of the inspection mission without and with the safety layer. Output: docs/mission.gif.

The view is the vertical plane through the winch and the UAV. Positions, cable length and slack come from the simulation. The cable is
drawn as a catenary of the simulated length that rests on the ground; the vehicles are drawn as symbols.
"""
import matplotlib
import numpy as np
from common import ROOT, load

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.patches import Circle, Ellipse, FancyBboxPatch  # noqa: E402

from safe_tether import mission  # noqa: E402
from safe_tether.condition import NOMINAL, S_MAX, S_MIN, WINCH_OFFSET  # noqa: E402
from safe_tether.simulate import simulate  # noqa: E402

BLUE, RED, INK, GRAY, BAND = "#2a78d6", "#c62828", "#1a1a1a", "#777777", "#e6f4ea"
SPEEDUP, FPS = 6, 12


def catenary(h, z, L, n=80):
    """Points of a cable of length L from (0, 0) to (h, z)."""
    x = np.linspace(0, h, n)
    if L <= np.hypot(h, z) * 1.0005: return x, z * x / h
    c = np.sqrt(L * L - z * z) / h
    q, hi = 1e-6, 50.0                                                            # solve sinh(q) / q = c by bisection
    for _ in range(60):
        mid = (q + hi) / 2
        q, hi = (mid, hi) if np.sinh(mid) / mid < c else (q, mid)
    a = h / (2 * q)
    x0 = h / 2 - a * np.arctanh(z / L)
    return x, a * (np.cosh((x - x0) / a) - np.cosh(x0 / a))


def main():
    M, g = mission.load(NOMINAL), load("gains")["50 Hz x1"]
    runs = [("Without safety layer", RED, simulate("original", g["shadow"], "none")),
            ("With the proposed safety layer", BLUE, simulate("shadow", g["shadow"], "proposed"))]
    height = M["uav"][:, 2] - M["ugv"][:, 2] - WINCH_OFFSET[2]
    base = WINCH_OFFSET[2] + .35                                                  # height of the winch above the ground
    across = np.maximum(M["cos_el"] * M["d"], .05)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 4.5), dpi=100, height_ratios=(1.9, 1), sharey="row", layout="constrained")
    artists = []
    for (title, color, R), top, low in zip(runs, *axes):
        top.set_title(title, color=color, fontweight="bold", fontsize=10)
        top.set(xlim=(-1.7, across.max() + 1.2), ylim=(-.25, height.max() + base + .9), aspect="equal")
        top.axis("off")
        top.axhspan(-.25, 0, color="#e4e4e4")
        top.add_patch(FancyBboxPatch((-1.15, .22), 1.3, .34, boxstyle="round,pad=.03", fc="#c9ced6", ec=INK, lw=.8))
        for x in (-.9, -.1): top.add_patch(Circle((x, .17), .17, fc="#444444", ec=INK, lw=.8))
        top.add_patch(Circle((0, base), .2, fc="white", ec=INK, lw=1))
        cable, = top.plot([], [], color=color, lw=2, solid_capstyle="round")
        body, = top.plot([], [], color=INK, lw=2.4)
        rotors = [top.add_patch(Ellipse((0, 0), .62, .1, fc="#b8bec7", ec=INK, lw=.7)) for _ in range(2)]
        note = top.text(.5, .97, "", transform=top.transAxes, ha="center", va="top", fontsize=9, fontweight="bold")
        low.axhspan(S_MIN, S_MAX, color=BAND)
        low.text(99, 2.9, "safe band", color="#2e7d32", ha="right", va="top")
        low.set(xlim=(0, 100), ylim=(-.6, 5), xlabel="time [s]")
        trace, = low.plot([], [], color=color, lw=1.6)
        dot, = low.plot([], [], "o", color=color, ms=5)
        artists.append((R, color, cable, body, rotors, note, trace, dot))
    axes[1, 0].set_ylabel("cable slack [m]")

    def frame(k):
        x, z = across[k], base + height[k]
        for R, color, cable, body, rotors, note, trace, dot in artists:
            n, broken = len(R["t"]), k >= len(R["t"])
            i = min(k, n - 1)
            if broken:
                cable.set_data([0, .35, .8], [base, .25, .03])
            else:
                cx, cz = catenary(x, height[k], R["L"][k])
                cable.set_data(cx, np.maximum(base + cz, .03))
            body.set_data([x - .38, x + .38], [z + .06, z + .06])
            for r, s in zip(rotors, (-.38, .38)): r.center = (x + s, z + .16)
            s = R["slack"][i]
            text = "cable breaks" if broken else "too loose" if s > S_MAX else "too tight" if s < S_MIN else "safe"
            note.set_text(text)
            note.set_color("#2e7d32" if text == "safe" else RED)
            trace.set_data(R["t"][:i + 1:10], R["slack"][:i + 1:10])
            dot.set_data([R["t"][i]], [s])
            dot.set_marker("X" if broken else "o")

    frames = range(0, len(M["t"]), round(SPEEDUP / FPS / NOMINAL.Ts))
    (ROOT / "docs").mkdir(exist_ok=True)
    FuncAnimation(fig, frame, frames).save(ROOT / "docs" / "mission.gif", PillowWriter(FPS))
    print("docs/mission.gif")


if __name__ == "__main__":
    main()
