"""
missions.py -- Six missions and engineering-based scoring (no arbitrary points).

Missions 1-3 are heat-driven piston runs that must END ON THE UPPER STOP.
Mission 4 adds a spring, Mission 5 is a polytropic process, Mission 6 is the solar drip irrigator.
evaluate() returns pass/fail for each requirement and a 0-100 score computed ONLY from
engineering quantities (target accuracy, heat used vs. a theoretical minimum, work/heat vs its
limit, energy-balance error).
"""
from dataclasses import dataclass, replace
import numpy as np
from thermo import PistonParams, simulate, R_AIR, CV_AIR, CP_AIR
from polytropic import PolyParams, simulate_poly, end_state
import irrigation as irr


@dataclass
class Mission:
    key: str
    title: str
    story: str
    objective: str
    kind: str                          # "heat" | "spring" | "poly" | "irrig"
    base: object                       # PistonParams / PolyParams / IrrigationDesign
    controls: tuple
    hint: str
    tlimit: float = None               # s, time limit (the run must finish within it)
    pw_label: str = "Heating power [kW] (negative = cooling)"
    pw_range: tuple = (-5.0, 5.0)
    du_range: tuple = (0.5, 40.0)
    du_step: float = 0.05
    sched: object = None               # builds the heat schedule from (slider power, slider time)
    eq_start: bool = False             # start the gas in equilibrium with the load
    emergency: bool = False
    pw_default: float = None
    du_default: float = None
    pw_step: float = 0.5


HEAT_BASE = dict(p0=200.0, t0=300.0, v0=0.010, area=0.05, x_min=0.20, x_max=0.60,
                 m_piston=20.0, f_applied=5000.0, f_friction=0.0)

MISSIONS = {
    "pressure": Mission(
        "pressure", "Mission 1 - Raise the Piston to the Top Stop",
        "A test chamber has a pressure sensor on the upper stop. The piston must travel all the "
        "way up and press against it, and the gas must then be brought to the target pressure.",
        "Within 30 s, finish with the piston ON the upper stop (V = 0.030 m3) and the pressure at "
        "200 kPa (+/-5 %).",
        "heat", PistonParams(**HEAT_BASE, schedule=[(2.0, 5.0)]), ("f_applied", "power", "duration"),
        "Stage 1: the piston floats at the load pressure P_eq while the volume triples. "
        "Stage 2: once it sits on the stop, extra heat raises P at constant volume. "
        "Pick a load with P_eq below 200 kPa, then size the total heat.", tlimit=30.0),
    "heat": Mission(
        "heat", "Mission 2 - Reach the Top Stop and 600 K with Minimum Heat",
        "Warm the air to 600 K with the piston raised onto the upper stop, using as little heat "
        "as possible. Heat is expensive on this spacecraft.",
        "Finish with the piston on the upper stop and T = 600 K (+/-1 %) within 60 s, never "
        "above 450 kPa. Score rewards heat close to the theoretical minimum.",
        "heat", PistonParams(**HEAT_BASE, schedule=[(2.0, 5.0)]), ("f_applied", "power", "duration"),
        "The piston must rise, so the gas does work against the load: Q = m cv dT + W. "
        "A lighter load means less work to lift the piston. What is the lightest load allowed "
        "by the 450 kPa limit and the stop?"),
    "work": Mission(
        "work", "Mission 3 - Lift the Load Exactly to the Stop",
        "Use the hot gas to push the piston up to the upper stop and deliver boundary work, "
        "efficiently.",
        "Within 30 s, deliver at least 3 kJ of boundary work, finish ON the upper stop, T <= 800 K "
        "and P <= 400 kPa. Score rewards a high work / heat ratio.",
        "heat", PistonParams(p0=100.0, t0=300.0, v0=0.030, area=0.05, x_min=0.60, x_max=1.00,
                             m_piston=20.0, f_applied=0.0, f_friction=0.0, schedule=[(2.0, 5.0)]),
        ("f_applied", "power", "duration"),
        "W = P_eq (Vmax - V0), so a heavier load gives more work per metre. For a free piston "
        "W/Q = R/cp (28.6 %); heat that arrives AFTER the piston hits the stop does no work.", tlimit=30.0),
    "spring": Mission(
        "spring", "Mission 4 - Compress the Spring",
        "A spring sits above the piston, like the spring-loaded cylinder from class. It engages "
        "once the piston passes the spring height. Compress it all the way to the top stop.",
        "Within 30 s, finish with the piston on the upper stop, P <= 300 kPa and T <= 850 K. Score rewards "
        "using no more heat than needed to reach the stop.",
        "spring", PistonParams(p0=0.0, t0=300.0, v0=0.020, area=0.05, x_min=0.20, x_max=0.60,
                               m_piston=10.0, f_applied=0.0, f_friction=0.0,
                               k_spring=20000.0, x_spring=0.40, schedule=[(2.0, 5.0)]),
        ("k_spring", "power", "duration"),
        "Below the spring height P is constant (P_eq); above it P rises linearly with slope "
        "k/A^2. A stiffer spring needs a higher pressure at the stop, so more heat.", tlimit=30.0),
    "poly": Mission(
        "poly", "Mission 5 - Choose the Process Exponent",
        "A gas spring expands 3x from 600 kPa, 450 K to the upper stop along P V^n = const. "
        "You choose the heat-transfer arrangement, which sets n.",
        "Choose n so the final pressure is 150 kPa (+/-5 %) and the process needs no more than "
        "6 kJ of heat. Score rewards accuracy and low heat.",
        "poly", PolyParams(p1=600.0, t1=450.0, v1=0.010, n=1.3, ratio=3.0),
        ("n",),
        "P2 = P1 (V1/V2)^n, so n = ln(P1/P2) / ln(V2/V1). Then Q = dU + W."),
    "irrig": Mission(
        "irrig", "Mission 6 - Solar Drip Irrigator",
        "A solar-heated gas cylinder pushes a syringe plunger (a hydraulic press) to water two "
        "plants through a check valve and a split valve. Design the collector, the plunger "
        "bore and the valve split.",
        "Deliver 0.60 L to the Fern and 1.00 L to the Tomato (each +/-10 %) in one day, with the "
        "gas below 1000 K.",
        "irrig", irr.IrrigationDesign(), ("collector_m2", "bore_cm", "split_tomato"),
        "Water = A_w x stroke, so total litres = (bore area) x (distance the piston rises). "
        "Heat must lift the piston against P_drip x A_w; pick the split = tomato / total."),
    "cooling": Mission(
        "cooling", "Mission 7 - EMERGENCY: Cooling-System Failure",
        "ALARM! A heater relay is stuck ON: it keeps pumping 1.0 kW into a sealed test cylinder. The "
        "gas is already at 700 K and the cylinder is rated for 520 kPa. After a 2 s reaction delay you "
        "can switch on emergency cooling. If pressure passes the rating, the relief valve opens "
        "and the test is lost.",
        "Within 12 s, bring the gas to 400 K (+/-5 %) and never exceed 520 kPa. "
        "Score rewards a fast, controlled shutdown.",
        "heat", PistonParams(p0=450.0, t0=700.0, v0=0.030, area=0.05, x_min=0.20, x_max=0.60,
                             m_piston=20.0, f_applied=5000.0, f_friction=0.0,
                             p_safe=520.0, t_safe=1000.0, schedule=[(1.0, 2.0)]),
        ("power", "duration"),
        "Net power into the gas = heater (+1.0 kW) - cooling. The gas must lose m cv (T - 400 K) of "
        "energy, so (cooling - 1.0 kW) x time must equal that amount. Check how fast pressure rises "
        "while you wait.",
        tlimit=12.0, pw_label="Emergency cooling power [kW]", pw_range=(0.0, 8.0),
        du_range=(0.5, 10.0), du_step=0.05, sched=lambda c, d: [(1.0, 2.0), (1.0 - c, d)], emergency=True,
        pw_default=2.0, du_default=3.0, pw_step=0.1),
    "insulation": Mission(
        "insulation", "Mission 8 - Damaged Insulation: Heat It Efficiently",
        "The cylinder's lagging is damaged (only 30 % insulation quality) in a 290 K room, so heat "
        "leaks out through the walls the whole time the gas is warm. Heating is billed by "
        "the kilojoule.",
        "Within 15 s, finish with the piston on the upper stop and the gas at 500 K (+/-3 %), "
        "using as little heater energy as possible.",
        "heat", PistonParams(p0=0.0, t0=290.0, v0=0.020, area=0.05, x_min=0.20, x_max=0.60,
                             m_piston=20.0, f_applied=0.0, f_friction=0.0, t_amb=290.0,
                             insulation=0.30, p_safe=450.0, t_safe=700.0, schedule=[(2.0, 5.0)]),
        ("power", "duration"),
        "Heat lost = UA x (T - T_ambient) x time, so a slow heating run gives the walls more time to "
        "leak. Compare the 'lost to ambient' ribbon in the energy-flow diagram for different powers.",
        tlimit=15.0, pw_label="Heater power [kW]", pw_range=(0.5, 5.0), du_range=(0.5, 15.0),
        du_step=0.02, eq_start=True, emergency=True,
        pw_default=2.0, du_default=3.0, pw_step=0.1),
    "leak": Mission(
        "leak", "Mission 9 - EMERGENCY: Leaking Seal",
        "A seal is leaking: while the cylinder is above atmospheric pressure, gas escapes and carries "
        "its internal energy out with it. The piston must still reach the upper stop and build "
        "pressure before the technician arrives. Heat too slowly and you lose the gas.",
        "Within 20 s, finish with the piston on the upper stop and 250 kPa (+/-5 %), without "
        "exceeding 450 kPa or 1000 K.",
        "heat", PistonParams(p0=0.0, t0=300.0, v0=0.015, area=0.05, x_min=0.20, x_max=0.60,
                             m_piston=20.0, f_applied=5000.0, f_friction=0.0, t_amb=300.0,
                             leak=0.04, p_safe=450.0, t_safe=1000.0, schedule=[(2.0, 5.0)]),
        ("power", "duration"),
        "Leak rate is proportional to (P - P_atm) and to the mass still inside, so a high heating "
        "power finishes the job before much gas has escaped. Watch the molecule count in the "
        "cylinder.",
        tlimit=20.0, pw_label="Heater power [kW]", pw_range=(0.5, 6.0), du_range=(0.5, 20.0),
        du_step=0.02, eq_start=True, emergency=True,
        pw_default=2.0, du_default=3.0, pw_step=0.1),
}


def ideal_heat_to(p, T_target):
    """Heat (kJ) an IDEAL device (perfect insulation, no leak) needs to bring the gas from the start
    state to T_target, found from the exact engine."""
    ideal = replace(p, insulation=1.0, leak=0.0, p_safe=0.0, t_safe=0.0, schedule=[(1.0, 400.0)])
    r = simulate(ideal, dt=0.1)
    return float(np.interp(T_target, r.T, r.Q))


def build_params(mission: Mission, f_applied=None, power=None, duration=None, k_spring=None):
    p = mission.base
    if mission.kind == "spring":
        p = replace(p, k_spring=float(k_spring if k_spring is not None else p.k_spring),
                    schedule=[(float(power), float(duration))])
        return replace(p, p0=p.p_eq)
    if f_applied is not None:
        p = replace(p, f_applied=float(f_applied))
    sched = mission.sched(float(power), float(duration)) if mission.sched else [(float(power), float(duration))]
    p = replace(p, schedule=sched)
    return replace(p, p0=p.p_eq) if mission.eq_start else p


def _top(res):
    return bool(res.V[-1] >= res.params.v_max - 1e-9)


def _score(checks, breakdown):
    passed = all(c[2] for c in checks)
    s = float(sum(breakdown.values()))
    return passed, (s if passed else min(s, 49.0))


def evaluate(mission: Mission, res):
    """Return dict(checks=[...], passed=bool, score=0..100, breakdown={...}).
    `res` is a thermo.Result (kinds heat/spring/poly) or an irrigation.IrrigationRun."""
    if mission.kind == "irrig":
        return irr.evaluate_run(res)
    p, m = res.params, res.mass
    E_bal = float(np.abs(res.energy_error).max())
    Q_in, W_out = float(res.Q[-1]), float(res.W[-1])
    eok = 10.0 * (E_bal < 1e-6)
    info, bd = "", {}

    if mission.key == "pressure":
        P_end = float(res.P[-1]); err = abs(P_end - 200.0) / 200.0
        checks = [("Piston on the upper stop (V = 0.030 m3)", f"V = {res.V[-1]:.4f} m3", _top(res)),
                  ("Final pressure within 5 % of 200 kPa", f"{P_end:.1f} kPa", err <= 0.05)]
        acc = max(0.0, 1 - err / 0.05)
        bd = {"Target accuracy (60 %)": 60 * acc, "Top stop reached (30 %)": 30.0 * _top(res),
              "Energy balance closes (10 %)": eok}
    elif mission.key == "heat":
        T_end, P_peak, t_end = float(res.T[-1]), float(res.P.max()), float(res.t[-1])
        err = abs(T_end - 600.0) / 600.0
        # lower bound: gas must end at 600 K on the stop; the least work is against atmosphere only
        Q_min = m * CV_AIR * (600.0 - p.t0) + p.p_atm * (p.v_max - p.v0)
        checks = [("Piston on the upper stop", f"V = {res.V[-1]:.4f} m3", _top(res)),
                  ("Final temperature within 1 % of 600 K", f"{T_end:.1f} K", err <= 0.01),
                  ("Pressure never above 450 kPa", f"peak {P_peak:.1f} kPa", P_peak <= 450.0),
                  ("Finished within 60 s", f"{t_end:.1f} s", t_end <= 60.0 + 1e-9)]
        ok = all(c[2] for c in checks)
        eff = min(1.0, Q_min / Q_in) if Q_in > 0 else 0.0
        bd = {"Heat efficiency Q_min/Q_used (70 %)": 70 * eff * ok, "All requirements met (20 %)": 20.0 * ok,
              "Energy balance closes (10 %)": eok}
        info = f"Lower bound on heat (lift against atmosphere only): {Q_min:.2f} kJ; used: {Q_in:.2f} kJ"
    elif mission.key == "work":
        T_peak, P_peak = float(res.T.max()), float(res.P.max())
        ratio = W_out / Q_in if Q_in > 0 else 0.0; limit = R_AIR / CP_AIR
        checks = [("Boundary work >= 3 kJ", f"{W_out:.2f} kJ", W_out >= 3.0),
                  ("Piston on the upper stop", f"V = {res.V[-1]:.4f} m3", _top(res)),
                  ("Temperature <= 800 K", f"peak {T_peak:.0f} K", T_peak <= 800.0),
                  ("Pressure <= 400 kPa", f"peak {P_peak:.0f} kPa", P_peak <= 400.0)]
        ok = all(c[2] for c in checks)
        bd = {"Work/heat vs limit R/cp = 28.6 % (70 %)": 70 * min(1.0, ratio / limit) * ok,
              "Requirements met (20 %)": 20.0 * ok, "Energy balance closes (10 %)": eok}
        info = f"W/Q = {100*ratio:.1f} % (limit {100*limit:.1f} %)"
    elif mission.key == "spring":
        T_peak, P_peak = float(res.T.max()), float(res.P.max())
        # heat needed just to arrive on the stop: dU + W along the spring line
        P_stop = p.p_eq + p.beta * (p.v_max - p.v_spring)
        T_stop = P_stop * p.v_max / (m * R_AIR)
        V0, Vs, Vm = p.v0, p.v_spring, p.v_max
        W_stop = p.p_eq * (max(Vs, V0) - V0) + 0.5 * (p.p_eq + P_stop) * (Vm - max(Vs, V0)) \
            if Vm > Vs else p.p_eq * (Vm - V0)
        Q_need = m * CV_AIR * (T_stop - p.t0) + W_stop
        checks = [("Piston on the upper stop", f"V = {res.V[-1]:.4f} m3", _top(res)),
                  ("Pressure <= 300 kPa", f"peak {P_peak:.0f} kPa", P_peak <= 300.0),
                  ("Temperature <= 850 K", f"peak {T_peak:.0f} K", T_peak <= 850.0)]
        ok = all(c[2] for c in checks)
        eff = min(1.0, Q_need / Q_in) if Q_in > 0 else 0.0
        bd = {"Heat used vs heat needed to reach the stop (70 %)": 70 * eff * ok,
              "Requirements met (20 %)": 20.0 * ok, "Energy balance closes (10 %)": eok}
        info = f"Heat needed to just reach the stop: {Q_need:.2f} kJ; used: {Q_in:.2f} kJ"
    elif mission.key == "cooling":
        T_end, P_peak, t_end = float(res.T[-1]), float(res.P.max()), float(res.t[-1])
        err = abs(T_end - 400.0) / 400.0
        checks = [("No safety-limit failure (<= 520 kPa)", f"peak {P_peak:.0f} kPa", not res.failed),
                  ("Final temperature within 5 % of 400 K", f"{T_end:.0f} K", err <= 0.05),
                  ("Shutdown completed within 12 s", f"{t_end:.1f} s", t_end <= 12.0 + 1e-9)]
        ok = all(c[2] for c in checks)
        bd = {"Target accuracy (50 %)": 50 * max(0.0, 1 - err / 0.05) * ok,
              "Speed: time left of the 12 s limit (30 %)": 30 * max(0.0, 1 - t_end / 12.0) * ok,
              "Pressure margin to the rating (10 %)": 10 * max(0.0, 1 - P_peak / 520.0) * ok,
              "Energy balance closes (10 %)": eok}
        info = (f"Net heat added to the gas: {res.Q[-1]:.1f} kJ (negative = cooled); "
                f"peak pressure {P_peak:.0f} kPa vs rating 520 kPa")
    elif mission.key == "insulation":
        T_end, t_end = float(res.T[-1]), float(res.t[-1])
        err = abs(T_end - 500.0) / 500.0
        Q_h, Q_l = float(res.Q_heater[-1]), float(res.Q_loss[-1])
        Q_ideal = ideal_heat_to(p, 500.0)
        checks = [("No safety-limit failure", f"peak {res.P.max():.0f} kPa, {res.T.max():.0f} K", not res.failed),
                  ("Piston on the upper stop", f"V = {res.V[-1]:.4f} m3", _top(res)),
                  ("Final temperature within 3 % of 500 K", f"{T_end:.0f} K", err <= 0.03),
                  ("Finished within 15 s", f"{t_end:.1f} s", t_end <= 15.0 + 1e-9)]
        ok = all(c[2] for c in checks)
        eff = min(1.0, Q_ideal / Q_h) if Q_h > 0 else 0.0
        bd = {"Heater energy vs perfect-insulation minimum (70 %)": 70 * eff * ok,
              "Requirements met (20 %)": 20.0 * ok, "Energy balance closes (10 %)": eok}
        info = (f"Heater energy {Q_h:.2f} kJ; lost to ambient {Q_l:.2f} kJ ({100 * Q_l / Q_h:.0f} %); "
                f"minimum with perfect insulation {Q_ideal:.2f} kJ")
    elif mission.key == "leak":
        P_end, t_end = float(res.P[-1]), float(res.t[-1])
        err = abs(P_end - 250.0) / 250.0
        left = float(res.m_hist[-1] / res.m_hist[0])
        checks = [("No safety-limit failure (450 kPa, 1000 K)", f"peak {res.P.max():.0f} kPa, {res.T.max():.0f} K", not res.failed),
                  ("Piston on the upper stop", f"V = {res.V[-1]:.4f} m3", _top(res)),
                  ("Final pressure within 5 % of 250 kPa", f"{P_end:.1f} kPa", err <= 0.05),
                  ("Finished within 20 s", f"{t_end:.1f} s", t_end <= 20.0 + 1e-9)]
        ok = all(c[2] for c in checks)
        Q_h = float(res.Q_heater[-1])
        bd = {"Pressure accuracy (50 %)": 50 * max(0.0, 1 - err / 0.05) * ok,
              "Gas retained (40 %)": 40 * left * ok, "Energy balance closes (10 %)": eok}
        info = f"Gas left in the cylinder: {100 * left:.0f} %; heater energy {Q_h:.1f} kJ; carried out by the leak {res.E_leak[-1]:.2f} kJ"
    else:  # poly
        e = end_state(PolyParams(**{**mission.base.__dict__, "n": res.n_poly}))
        err = abs(e["P2"] - 150.0) / 150.0
        checks = [("Final pressure within 5 % of 150 kPa", f"{e['P2']:.1f} kPa", err <= 0.05),
                  ("Heat needed <= 6 kJ", f"Q = {e['Q']:.2f} kJ", e["Q"] <= 6.0)]
        ok = all(c[2] for c in checks)
        bd = {"Pressure accuracy (60 %)": 60 * max(0.0, 1 - err / 0.05) * (err <= 0.05),
              "Heat within budget (30 %)": 30 * ok, "Energy balance closes (10 %)": eok}
        info = f"n = {res.n_poly:.3f};  Q = {e['Q']:.2f} kJ,  W = {e['W']:.2f} kJ,  dU = {e['dU']:.2f} kJ"
    if mission.key in ("pressure", "work", "spring") and mission.tlimit:
        t_end = float(res.t[-1])
        checks.append((f"Finished within {mission.tlimit:.0f} s", f"{t_end:.1f} s", t_end <= mission.tlimit + 1e-9))
    passed, score = _score(checks, bd)
    return dict(checks=checks, passed=passed, score=score, breakdown=bd, info=info, energy_error=E_bal)


# Reference solutions: one setting per mission that meets every requirement (used by the validation page)
REFERENCE = {
    "pressure": dict(f_applied=0.0, power=1.0, duration=12.1),
    "heat": dict(f_applied=0.0, power=1.0, duration=7.05),
    "work": dict(f_applied=2250.0, power=1.0, duration=14.3),
    "spring": dict(k_spring=20000.0, power=1.0, duration=10.05),
    "poly": dict(n=1.26),
    "irrig": dict(collector_m2=0.9, bore_cm=10.0, split_tomato=0.62),
    "cooling": dict(power=8.0, duration=2.35),
    "insulation": dict(power=5.0, duration=1.14),
    "leak": dict(power=4.0, duration=4.02),
}


def run_reference(key):
    """Run the reference solution of a mission and return its evaluation dict."""
    M, a = MISSIONS[key], REFERENCE[key]
    if M.kind == "poly":
        res = simulate_poly(PolyParams(**{**M.base.__dict__, "n": a["n"]}))
    elif M.kind == "irrig":
        return irr.evaluate_run(irr.run(irr.IrrigationDesign(a["collector_m2"], a["bore_cm"], a["split_tomato"])))
    else:
        res = simulate(build_params(M, a.get("f_applied"), a.get("power"), a.get("duration"), a.get("k_spring")))
    return evaluate(M, res)
