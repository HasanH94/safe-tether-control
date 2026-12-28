"""Closed loop of controller, safety filter, winch drive and cable for one mission."""
import numpy as np

from . import controllers, filters
from .condition import NOMINAL, PLANTS, S_MAX, S_MIN, S_SAFE, T_BREAK
from .mission import load
from .plant import Cable, WinchDrive, measured_length
from .uav import TetheredFlight


class Diverged(ArithmeticError):
    """The command of the controller is no longer finite or exceeds the voltage of the drive."""


def simulate(controller="shadow", gains=None, filter="proposed", gamma_Ts=None, cond=NOMINAL, request="unsafe", plant="nominal",
             seed=0, wind=None, load_change=None, filter_options=None, margin=0.0):
    """Simulate one mission and return its signals.

    controller      "pid" or a learning law of controllers.LAWS;   gains: its gains
    filter          name of a filter in filters.NAMES;   gamma_Ts: decay rate of the published filters
    request         "unsafe" (distance between the targets of the vehicles) or "safe" (slack of 1 m)
                    or "limited" (unsafe request limited to the safe band minus the margin [m] at both limits)
    plant           key of condition.PLANTS
    wind            None: recorded motion of the UAV;   number: simulated quadcopter with this wind speed [kn]
    load_change     dict(t, m, friction): new inertia and additional friction from the time t on
    filter_options  further options of the filter, for example use_fallback=False or other bounds
    """
    M, Ts, pl = load(cond), cond.Ts, PLANTS[plant]
    noise = np.random.default_rng(1000 + seed)
    cable = Cable(100 + seed, cond.gust)
    uav = None if wind is None else TetheredFlight(M, Ts, wind, seed)
    T_bar = cable.tension_bound(S_MIN - 0.05, M["d"].max() + (0.0 if uav is None else 2.0), M["cos_el"].max() if uav is None else 1.0)
    drive = WinchDrive(cond.motor, M["d"][0] + S_SAFE, pl["m"])
    ctrl = controllers.make(controller, gains)
    safety = filters.make(filter, {**cond.bounds(T_bar), **(filter_options or {})}, gamma_Ts)

    n = len(M["t"])
    R = {k: np.zeros(n) for k in ("t", "L", "d", "request", "T", "u", "u_n")}
    broken, infeasible, accel, dd_prev = None, 0, 0.0, None
    for k in range(n):
        d, dd, cos_el = (M["d"][k], M["dd"][k], M["cos_el"][k]) if uav is None else (uav.d, uav.dd, uav.cos_el)
        accel, dd_prev = max(accel, 0.0 if dd_prev is None else abs(dd - dd_prev) / Ts), dd
        ref = (d + S_SAFE, dd, 0.0) if request == "safe" else M["unsafe"][k]
        if request == "limited" and not S_MIN + margin <= ref[0] - d <= S_MAX - margin:
            ref = (d + (S_MIN + margin if ref[0] - d < S_MIN + margin else S_MAX - margin), dd, 0.0)
        L, v, F = drive.length, drive.speed, drive.force
        L_meas = measured_length(L, pl["noise"], noise)
        T = cable.tension(L, d, cos_el)
        if T > T_BREAK:
            broken, n = M["t"][k], k
            break

        u_n = ctrl.command(L_meas, v, ref, d, dd)
        u_sat = u = float(np.clip(u_n, -cond.u_bar, cond.u_bar))
        if safety is not None:
            u, feasible = safety(u_sat, L_meas, v, F, d, dd)
            infeasible += not feasible
        ctrl.update(u_n, F, Ts, blocked=abs(u - u_sat) > 1e-9 or abs(u_n - u_sat) > 1e-9)

        V = drive.voltage_for(u, Ts)
        if not abs(V) <= drive.p["V_max"] + 1e-9:
            raise Diverged(f"voltage {V} at t = {M['t'][k]:.2f} s")
        for key, x in zip(R, (M["t"][k], L, d, ref[0], T, u, u_n)):
            R[key][k] = x
        load_torque = drive.p["rc"] * (T + pl["friction"] * np.sign(drive.w))
        if load_change and k + 1 >= int(round(load_change["t"] / Ts)):
            drive.p["J"] = load_change["m"] * drive.p["rc"] ** 2
            load_torque += drive.p["rc"] * load_change["friction"] * np.sign(drive.w)
        drive.step(V, Ts, load_torque)
        if uav is not None:
            uav.step(T)
        cable.step(Ts)
    R = {k: x[:n] for k, x in R.items()}
    return dict(R, slack=R["L"] - R["d"], broken=broken, infeasible=infeasible, uav_accel=accel, T_bar=T_bar, Ts=Ts, u_bar=cond.u_bar)
