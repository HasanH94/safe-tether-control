"""Safety filters of the comparison. make(name, bounds, gamma_Ts) builds a filter; NAMES gives the labels of the paper."""
from .base import Decision, SafetyFilter
from .dcbf import DCBF, DelayCompensatedDCBF
from .predictive import Predictive
from .proposed import ProposedFilter
from .published import InputDelay, MeasurementRobust, RobustSampledData, SampledDataDelay

NAMES = {
    "none": "no safety layer",
    "dcbf": "DCBF [11]",
    "predictive": "predictive [26]",
    "dcbf_delay": "DCBF, delay-comp.",
    "measurement_robust": "measurement-robust [22]",
    "input_delay": "input delay [23]",
    "dcbf_delay_margin": "DCBF, delay-comp., 5 cm",
    "robust_sampled_data": "robust sampled-data [20]",
    "sampled_data_delay": "sampled-data, delay [25]",
    "proposed": "proposed",
}
TUNED = ("measurement_robust", "robust_sampled_data", "input_delay", "sampled_data_delay")     # need a decay rate per condition

_CLASSES = dict(dcbf=DCBF, dcbf_delay=DelayCompensatedDCBF, predictive=Predictive, proposed=ProposedFilter,
                measurement_robust=MeasurementRobust, robust_sampled_data=RobustSampledData, input_delay=InputDelay,
                sampled_data_delay=SampledDataDelay)


def make(name, bounds, gamma_Ts=None, **options):
    """Filter by name (None for "none"); bounds as returned by Condition.bounds."""
    if name == "none":
        return None
    if name == "dcbf_delay_margin":
        return DelayCompensatedDCBF(margin=0.05, **bounds, **options)
    if name in TUNED:
        assert gamma_Ts is not None, f"{name} needs a decay rate"
        options["gamma_Ts"] = gamma_Ts
    return _CLASSES[name](**bounds, **options)
