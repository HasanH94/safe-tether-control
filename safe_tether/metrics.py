"""Metrics of one simulated mission."""
import numpy as np

from .condition import S_MAX, S_MIN

SETTLED = 0.02        # error at which a returned request counts as reached [m]


def evaluate(R, request="unsafe"):
    """unsafe       slack left the band or the cable broke;   depth: largest violation [m]
    iae             integral absolute error [m s] after 2 s, while the request is at least 0.1 m inside the band
    settling        median time until the error is below 2 cm after the request returned to the band [s]
    correction      median difference between applied and requested force while the request is blocked [N]
    above_limit     share of the blocked time in which the requested force exceeds the motor limit [%]"""
    t, s, wanted = R["t"], R["slack"], R["request"] - R["d"]
    error, blocked = np.abs(R["L"] - R["request"]), (wanted < S_MIN) | (wanted > S_MAX)
    count = t > 2
    if request == "unsafe":
        count &= (wanted >= S_MIN + 0.1) & (wanted <= S_MAX - 0.1)
    late = blocked & (t > 2)
    depth = max(0.0, S_MIN - s.min(), s.max() - S_MAX)
    settling = _settling(t, blocked, error) if request == "unsafe" else []
    return dict(unsafe=bool(depth > 0 or R["broken"] is not None), broken=R["broken"] is not None, depth=float(depth),
                s_min=float(s.min()), s_max=float(s.max()), iae=float(np.sum(error[count]) * R["Ts"]), counted=float(count.sum() * R["Ts"]),
                infeasible=int(R["infeasible"]), settling=[float(x) for x in settling],
                correction=float(np.median(np.abs(R["u"] - R["u_n"])[late])) if late.any() else np.nan,
                above_limit=float(100 * np.mean(np.abs(R["u_n"][blocked]) > R["u_bar"])) if request == "unsafe" and blocked.any() else np.nan,
                uav_accel=float(R["uav_accel"]))


def _settling(t, blocked, error):
    out = []
    for i in np.where(np.diff(blocked.astype(int)) == -1)[0] + 1:
        j = i
        while j < len(t) and not blocked[j] and error[j] >= SETTLED:
            j += 1
        if j < len(t) and not blocked[j]:
            out.append(t[j] - t[i])
    return out
