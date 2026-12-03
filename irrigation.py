"""
irrigation.py -- Real-world application: a solar-thermal "hydraulic press" drip irrigator.

A sun-heated gas cylinder (the piston-cylinder from the rest of the app) pushes a rod that
drives a plunger in a water syringe. This is a hydraulic press: the same rod force acts on a
gas piston of area A_g and a water plunger of area A_w, so

    water pressure   P_w = F_rod / A_w            (gauge)
    water delivered  dV_w = A_w * dx = dV_gas * (A_w / A_g)

The drip line (emitters + tubing + height) is the LOAD on the gas piston: it needs a gauge
pressure P_drip at the plunger, which appears on the gas piston as an applied force
F = P_drip * A_w. A check valve stops water from flowing backwards when the gas cools, so the
cumulative water delivered only ever increases. A valve splits the flow between two plants.

No new physics: the gas side is thermo.simulate(); this module only builds its inputs from the
design choices and post-processes the water side.
"""
from dataclasses import dataclass, replace
import numpy as np
from thermo import PistonParams, simulate, R_AIR, CV_AIR, CP_AIR, T_CP_LIMIT

DAY_SECONDS = 12.0           # one sunrise-to-sunset day is animated in 12 s of model time
DAY_SEGMENTS = 12            # 1 segment per "hour" (1 s)
P_DRIP = 100.0               # kPa gauge needed at the plunger by the emitters
A_GAS = 0.05                 # m^2  gas piston area (fixed hardware)
X_MIN, X_MAX = 0.10, 0.50    # m    piston travel (plunger empty at X_MAX)
X_START = 0.15               # m    syringe full at the start of the day
T_START = 290.0              # K    cool morning air
SOLAR_PEAK_FLUX = 0.60       # kW per m^2 of collector at noon (after collector efficiency)
PLANTS = (("Fern", 0.60), ("Tomato", 1.00))      # (name, litres required per day)
TOL = 0.10                   # +/-10 % of the requirement counts as "watered correctly"


@dataclass
class IrrigationDesign:
    collector_m2: float = 0.5     # collector area [m^2]
    bore_cm: float = 10.0         # syringe plunger diameter [cm]
    split_tomato: float = 0.6     # fraction of the water routed to the tomato [0-1]

    @property
    def a_water(self): return float(np.pi * (self.bore_cm / 100.0) ** 2 / 4.0)
    @property
    def ratio(self): return self.a_water / A_GAS
    @property
    def capacity_l(self): return 1000.0 * self.a_water * (X_MAX - X_START)


def sun_schedule(collector_m2):
    """Half-sine solar heating over the day: one (power kW, duration s) segment per hour."""
    seg = DAY_SECONDS / DAY_SEGMENTS
    return [(SOLAR_PEAK_FLUX * collector_m2 * float(np.sin(np.pi * (i + 0.5) / DAY_SEGMENTS)), seg)
            for i in range(DAY_SEGMENTS)]


def gas_params(d: IrrigationDesign) -> PistonParams:
    f_load = P_DRIP * d.a_water * 1000.0                    # N : emitters back-pressure on plunger
    p = PistonParams(p0=100.0, t0=T_START, v0=A_GAS * X_START, area=A_GAS, x_min=X_MIN, x_max=X_MAX,
                     m_piston=0.0, f_applied=f_load, f_friction=0.0,
                     schedule=sun_schedule(d.collector_m2))
    return replace(p, p0=p.p_eq)


@dataclass
class IrrigationRun:
    design: IrrigationDesign
    res: object
    t: np.ndarray
    water_l: np.ndarray          # cumulative litres delivered (check valve: never decreases)
    fern_l: np.ndarray
    tomato_l: np.ndarray
    p_water: np.ndarray          # gauge pressure at the plunger [kPa]
    force: np.ndarray            # rod force [N]
    sun_kw: np.ndarray           # collector power at each sample [kW]
    reached_stop: bool
    notes: list


def run(d: IrrigationDesign, dt=0.05) -> IrrigationRun:
    p = gas_params(d)
    res = simulate(p, dt=dt)
    x0 = res.x[0]
    stroke = np.maximum.accumulate(res.x - x0)               # check valve
    water_l = 1000.0 * d.a_water * stroke
    p_gas_gauge = res.P - p.p_atm
    force = p_gas_gauge * A_GAS * 1000.0
    p_water = force / d.a_water / 1000.0
    sun = np.zeros_like(res.t)
    seg = DAY_SECONDS / DAY_SEGMENTS
    for i, tt in enumerate(res.t):
        k = min(int(tt / seg), DAY_SEGMENTS - 1)
        sun[i] = sun_schedule(d.collector_m2)[k][0] if tt < DAY_SECONDS else 0.0
    notes = list(res.notes)
    return IrrigationRun(d, res, res.t, water_l, water_l * (1 - d.split_tomato),
                         water_l * d.split_tomato, p_water, force, sun,
                         bool(res.V.max() >= p.v_max - 1e-9), notes)


def evaluate_run(r: IrrigationRun):
    """Pass/fail + 0-100 score from engineering quantities only."""
    fern_need, tom_need = PLANTS[0][1], PLANTS[1][1]
    fern, tom = float(r.fern_l[-1]), float(r.tomato_l[-1])
    e_f, e_t = abs(fern - fern_need) / fern_need, abs(tom - tom_need) / tom_need
    T_peak = float(r.res.T.max())
    E_bal = float(np.abs(r.res.energy_error).max())
    checks = [(f"Fern gets {fern_need:.2f} L (+/-10 %)", f"{fern:.2f} L", e_f <= TOL),
              (f"Tomato gets {tom_need:.2f} L (+/-10 %)", f"{tom:.2f} L", e_t <= TOL),
              (f"Gas stays below {T_CP_LIMIT:.0f} K (model valid)", f"peak {T_peak:.0f} K",
               T_peak <= T_CP_LIMIT)]
    ok = all(c[2] for c in checks)
    # solar heat actually needed vs. heat supplied (theoretical minimum from the First Law)
    Q_in = float(r.res.Q[-1]); W = float(r.res.W[-1])
    acc = 1.0 - 0.5 * (min(e_f, 2 * TOL) + min(e_t, 2 * TOL)) / (2 * TOL)
    eff = min(1.0, W / Q_in) / (R_AIR / CP_AIR) if Q_in > 0 else 0.0     # work/heat vs limit R/cp
    breakdown = {"Watering accuracy (60 %)": 60 * acc * ok,
                 "Heat -> pumping work vs limit R/cp (30 %)": 30 * min(1.0, eff) * ok,
                 "Energy balance closes (10 %)": 10.0 * (E_bal < 1e-6)}
    score = float(sum(breakdown.values())) if ok else float(min(sum(breakdown.values()), 49.0))
    info = (f"Gas did {W:.2f} kJ of work on {Q_in:.2f} kJ of solar heat "
            f"(W/Q = {100*W/Q_in if Q_in>0 else 0:.1f} %, limit {100*R_AIR/CP_AIR:.1f} %).")
    return dict(checks=checks, passed=ok, score=score, breakdown=breakdown, info=info,
                energy_error=E_bal)


def check_irrigation_engine(_row):
    d = IrrigationDesign()
    r = run(d)
    p = gas_params(d)
    ratio = d.a_water / A_GAS
    dV_gas = float(r.res.V.max() - r.res.V[0])
    rows = [
        _row("Irrigation: water delivered = dV_gas * A_w/A_g [L]", float(r.water_l[-1]),
             1000.0 * dV_gas * ratio, 1e-9),
        _row("Irrigation: hydraulic press P_w = F_rod / A_w equals drip pressure [kPa]",
             float(r.p_water[len(r.t) // 2]), P_DRIP, 1e-6),
        _row("Irrigation: fern + tomato = total delivered [L]", float(r.fern_l[-1] + r.tomato_l[-1]),
             float(r.water_l[-1]), 1e-12),
        _row("Irrigation: check valve, delivered water never decreases (worst negative step) [L]",
             float(min(0.0, np.min(np.diff(r.water_l)))), 0.0, 1e-12, relative=False),
        _row("Irrigation: gas energy balance closes [kJ]", float(np.abs(r.res.energy_error).max()),
             0.0, 1e-9, relative=False),
    ]
    big = run(IrrigationDesign(collector_m2=3.0))
    rows.append(_row("Irrigation: plunger empty -> delivery capped at syringe capacity [L]",
                     float(big.water_l[-1]), IrrigationDesign().capacity_l, 1e-9))
    return rows
