"""Constants of the winch drive and the ten operating conditions of the study.

All quantities refer to the rim of the drum: length L [m], speed v [m/s], force F [N].
"""
from dataclasses import dataclass, field

# DC motor and spool of the digital twin (Selim et al., ICMEW 2026)
MOTOR = dict(rc=0.05, Ra=0.062, La=0.002, Kt=0.275, Ke=0.275, J=0.1, Bf=6.7e-4, V_max=24.0, i_max=80.0, w_max=25.0)
WINCH_OFFSET = (-0.25, 0.0, 0.35)     # winch exit relative to the pose of the UGV [m]

S_MIN, S_MAX, S_SAFE = 0.3, 3.0, 1.0  # safe band and slack of the safe request [m]
M_LO, M_HI, M_N = 36.0, 44.0, 40.0    # inertia bounds and nominal inertia [kg]
NOISE_STD, NOISE_MAX = 0.01, 0.03     # length noise: standard deviation and bound [m]
T_BREAK = 200.0                       # breaking load of the cable [N]
DECAY = 0.6                           # decay factor per sample of the proposed filter and of the DCBF

# bound on the acceleration of the UAV-winch distance [m/s^2] for (control rate [Hz], flight speed factor)
UAV_ACCEL = {(50, 1): 6.0, (50, 2): 9.3, (50, 3): 12.7, (25, 1): 2.4, (25, 2): 4.7, (25, 3): 7.4,
             (10, 1): 1.0, (10, 2): 2.6, (10, 3): 5.4}


@dataclass(frozen=True)
class Condition:
    """Control rate [Hz], flight speed relative to the recorded mission, and gust intensity relative to the nominal one."""
    rate: int = 50
    speed: int = 1
    gust: int = 1
    motor: dict = field(init=False, compare=False, repr=False)

    def __post_init__(self):
        p = dict(MOTOR)
        if self.speed > 1:            # the drive is sized with the flight speed: same worst-case braking distance (0.204 m)
            v, a = 1.25 * self.speed, 6.0 * self.speed ** 2
            force = 44 * (v ** 2 / (2 * 0.204) + a) + 0.268 * v + 1 + 7
            p.update(w_max=25.0 * self.speed, i_max=force * 0.05 / 0.275, V_max=1e4)
        object.__setattr__(self, "motor", p)

    @property
    def Ts(self): return 1.0 / self.rate

    @property
    def a_bar(self): return UAV_ACCEL[self.rate, self.speed]

    @property
    def u_bar(self): return self.motor["Kt"] * self.motor["i_max"] / self.motor["rc"]

    @property
    def v_max(self): return self.motor["rc"] * self.motor["w_max"]

    @property
    def f_bar(self): return self.motor["Bf"] / self.motor["rc"] ** 2 * self.v_max + 1.0   # viscous part + 1 N

    @property
    def name(self): return f"{self.rate} Hz x{self.speed}" + (f" gust x{self.gust}" if self.gust != 1 else "")

    def bounds(self, T_bar):
        """Bounds that a safety filter receives; T_bar is the tension bound of the mission."""
        return dict(Ts=self.Ts, u_bar=self.u_bar, v_max=self.v_max, f_bar=self.f_bar, a_bar=self.a_bar, T_bar=T_bar)


CONDITIONS = [Condition(50, 1), Condition(50, 1, gust=5), Condition(50, 2), Condition(50, 3), Condition(25, 1),
              Condition(25, 2), Condition(25, 3), Condition(10, 1), Condition(10, 2), Condition(10, 3)]
NOMINAL = CONDITIONS[0]

# The five plants: inertia (None: 40 kg), measurement error, additional friction [N]
PLANTS = {
    "nominal": dict(m=None, noise="gauss", friction=0.0),
    "light": dict(m=M_LO, noise="uniform", friction=1.0),
    "heavy": dict(m=M_HI, noise="uniform", friction=1.0),
    "offset_pos": dict(m=None, noise="offset+", friction=0.0),
    "offset_neg": dict(m=None, noise="offset-", friction=0.0),
}
