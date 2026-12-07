"""
validation.py -- Quantitative validation of the Piston Lab thermodynamic model.

Run from a terminal:      python validation.py
Also imported by app.py to show the validation table inside the application.

Each check returns a row:  (name, computed, expected, error, passed, note)
The handout requires: energy conservation, mass conservation, initial-condition
consistency, piston motion vs applied forces, hand-calculation agreement, and
numerical stability under solver-setting changes.
"""
import numpy as np
from dataclasses import replace
from thermo import (PistonParams, simulate, R_AIR, CV_AIR, CP_AIR, G, check_params)


def _row(name, computed, expected, tol, note="", relative=True):
    err = abs(computed - expected)
    if relative and expected != 0:
        err = err / abs(expected)
    return dict(name=name, computed=computed, expected=expected,
                error=err, tol=tol, passed=bool(err <= tol), note=note)


# ---------------------------------------------------------------------------
def check_energy_and_mass(n_cases=300, seed=1):
    """Random parameter sets, random heat/cool schedules: First Law and gas law."""
    rng = np.random.default_rng(seed)
    worst_energy, worst_gas, n_ok = 0.0, 0.0, 0
    for _ in range(n_cases):
        area = rng.uniform(0.02, 0.1)
        x_min, x_max = rng.uniform(0.1, 0.3), rng.uniform(0.6, 1.2)
        v0 = area * rng.uniform(x_min, x_max)
        p = PistonParams(
            p0=rng.uniform(80, 500), t0=rng.uniform(250, 600), v0=v0, area=area,
            x_min=x_min, x_max=x_max, m_piston=rng.uniform(0, 80),
            f_applied=rng.uniform(0, 30000), f_friction=rng.uniform(0, 3000),
            schedule=[(rng.uniform(-3, 5), rng.uniform(1, 8)) for _ in range(3)])
        res = simulate(p, dt=0.1)
        worst_energy = max(worst_energy, np.abs(res.energy_error).max())
        worst_gas = max(worst_gas, res.gas_law_residual.max())
        n_ok += 1
    return [
        _row(f"Energy balance (U-U0)-(Q-W), worst of {n_ok} random runs [kJ]",
             worst_energy, 0.0, 1e-9, "First Law closes to round-off", relative=False),
        _row(f"Ideal gas / mass conservation |PV-mRT|/mRT, worst of {n_ok} runs",
             worst_gas, 0.0, 1e-12, "mass stays constant", relative=False),
    ]


def check_quiz_problem_5():
    """Hand calculation: Sample Quiz 3, Question 5 (0.5 kg air, 2000 kPa, 1000 K,
    cooled to 400 K, piston stops at V = 0.03 m3)."""
    A, p_atm = 0.1, 100.0
    p_eq = 2000.0
    f_applied = (p_eq - p_atm) * A * 1000.0            # N
    m, T1 = 0.5, 1000.0
    V1 = m * R_AIR * T1 / p_eq                         # 0.07175 m3
    p = PistonParams(p0=2000.0, t0=T1, v0=V1, area=A, x_min=0.3, x_max=1.0,
                     p_atm=p_atm, m_piston=0.0, f_applied=f_applied, f_friction=0.0)
    T_stop = p_eq * 0.03 / (m * R_AIR)                 # 418.1 K: piston reaches the stops
    Q_total = m * CP_AIR * (T_stop - T1) + m * CV_AIR * (400.0 - T_stop)
    p.schedule = [(-10.0, abs(Q_total) / 10.0)]
    r = simulate(p, dt=0.05)
    W_hand = p_eq * (0.03 - V1)                        # -83.5 kJ (quiz key: -83.6, rounding V1)
    P3_hand = m * R_AIR * 400.0 / 0.03                 # 1913.3 kPa (quiz key: 1913)
    return [
        _row("Quiz Q5: final temperature [K]", r.T[-1], 400.0, 1e-9),
        _row("Quiz Q5: final volume [m3] (piston on stops)", r.V[-1], 0.03, 1e-9),
        _row("Quiz Q5: final pressure [kPa]", r.P[-1], P3_hand, 1e-9,
             "hand calc 1913.3; answer key 1913"),
        _row("Quiz Q5: boundary work [kJ]", r.W[-1], W_hand, 1e-9,
             "answer key -83.6 uses V1 rounded to 0.0718"),
        _row("Quiz Q5: boundary work vs answer key -83.6 kJ", r.W[-1], -83.6, 0.002,
             "difference is rounding in the key"),
    ]


def check_quiz_problem_4_pressure():
    """Sample Quiz 3, Q4: 50 kg piston, A = 0.1 m2, P_atm = 100 kPa -> P = 104.9 kPa."""
    p = PistonParams(area=0.1, m_piston=50.0, f_applied=0.0, p_atm=100.0)
    return [_row("Quiz Q4: floating pressure P_atm + mg/A [kPa]", p.p_eq, 104.9, 5e-4,
                 "uses g = 9.81 here, key uses 9.8")]


def check_analytic_processes():
    rows = []
    # (a) constant pressure heating (piston free, no friction, starts in equilibrium)
    p = PistonParams(p0=205.25, t0=300.0, v0=0.02, schedule=[(1.0, 5.0)], f_friction=0.0)
    p = replace(p, p0=p.p_eq)
    m = p.mass
    r = simulate(p)
    dT = r.T[-1] - r.T[0]
    rows += [
        _row("Isobaric: dT = Q/(m cp) [K]", dT, 5.0 / (m * CP_AIR), 1e-9),
        _row("Isobaric: W = m R dT [kJ]", r.W[-1], m * R_AIR * dT, 1e-9),
        _row("Isobaric: W/Q = R/cp (independent of load)", r.W[-1] / r.Q[-1], R_AIR / CP_AIR, 1e-9),
        _row("Isobaric: pressure constant = P_eq [kPa]", float(np.ptp(r.P)), 0.0, 1e-9,
             "piston force balance", relative=False),
    ]
    # (b) constant volume heating: very heavy load, piston resting on the lower stop
    p = PistonParams(p0=200.0, t0=300.0, v0=0.01, f_applied=1e6, schedule=[(1.0, 2.0)])
    p = replace(p, v0=p.v_min)
    m = p.mass
    r = simulate(p)
    rows += [
        _row("Isochoric: dT = Q/(m cv) [K]", r.T[-1] - 300.0, 2.0 / (m * CV_AIR), 1e-9),
        _row("Isochoric: W = 0 [kJ]", r.W[-1], 0.0, 1e-12, relative=False),
        _row("Isochoric: P2/P1 = T2/T1", r.P[-1] / 200.0, r.T[-1] / 300.0, 1e-9),
    ]
    # (c) heavy load + low pressure + piston NOT on the stop: piston must be crushed
    #     to the lower stop (work done ON the gas, energy still balances)
    p = PistonParams(p0=200.0, t0=300.0, v0=0.02, f_applied=1e6, schedule=[(0.0, 1.0)])
    r = simulate(p)
    rows += [
        _row("Heavy load: piston ends on the lower stop [m3]", r.V[-1], p.v_min, 1e-9),
        _row("Heavy load: energy balance closes [kJ]", float(np.abs(r.energy_error).max()),
             0.0, 1e-9, relative=False)]
    return rows


def check_piston_force_balance():
    """Whenever the piston is moving, gas pressure must equal the force-balance
    pressure (P_up going up, P_dn going down)."""
    p = PistonParams(p0=200.0, t0=300.0, v0=0.02, f_applied=4000.0, f_friction=800.0,
                     schedule=[(2.0, 6.0), (-4.0, 6.0)])
    r = simulate(p, dt=0.02)
    worst = 0.0
    for i in range(1, len(r.t)):
        if "expanding" in r.regime[i]:
            worst = max(worst, abs(r.P[i] - p.p_up) / p.p_up)
        if "compressing" in r.regime[i]:
            worst = max(worst, abs(r.P[i] - p.p_dn) / p.p_dn)
    # work closure with friction: gas work = integral P dV (trapezoid on stored P, V)
    W_trap = float(np.sum(0.5 * (r.P[1:] + r.P[:-1]) * np.diff(r.V)))
    return [
        _row("Force balance: P - P_release while piston moves (relative)", worst, 0.0, 1e-9,
             "friction band: P_up/P_dn", relative=False),
        _row("Work: model W vs trapezoid integral of P dV [kJ]", r.W[-1], W_trap,
             2e-3, "independent numerical integration of the stored P-V path"),
    ]


def check_initial_consistency():
    p = PistonParams(p0=300.0, t0=300.0, v0=0.02, f_applied=0.0, schedule=[(0.0, 1.0)])
    r = simulate(p)     # out of equilibrium: piston is released
    rows = [_row("Release: energy balance closes incl. release work [kJ]",
                 float(np.abs(r.energy_error).max()), 0.0, 1e-9, relative=False),
            _row("Release: final pressure = P_eq [kPa]", r.P[-1], p.p_eq, 1e-9)]
    bad = replace(p, v0=1.0)           # outside stops -> must be rejected
    errs, _ = check_params(bad)
    rows.append(dict(name="Invalid initial volume is rejected", computed=len(errs),
                     expected=1, error=0.0 if errs else 1.0, tol=0.0,
                     passed=bool(errs), note="physically invalid input -> error"))
    return rows


def check_step_independence():
    base = PistonParams(p0=200.0, t0=300.0, v0=0.02, f_applied=4000.0, f_friction=500.0,
                        schedule=[(2.0, 4.0), (-3.0, 4.0), (1.5, 3.0)])
    finals = []
    for dt in (0.5, 0.05, 0.005):
        r = simulate(base, dt=dt)
        finals.append((r.T[-1], r.V[-1], r.W[-1]))
    finals = np.array(finals)
    spread = float(np.max(np.abs(finals - finals[1]) / np.abs(finals[1])))
    return [_row("Time-step independence: dt = 0.5, 0.05, 0.005 s (max rel. diff)",
                 spread, 0.0, 1e-9, "exact event-based integration", relative=False)]


def check_spring():
    """Spring-loaded piston: P-V slope, top-stop pressure, work, k->0 regression, random runs."""
    rows = []
    p = PistonParams(p0=150.0, t0=300.0, v0=0.02, area=0.05, x_min=0.2, x_max=1.5, m_piston=0.0,
                     f_applied=0.0, f_friction=0.0, k_spring=20000.0, x_spring=0.5,
                     schedule=[(5.0, 60.0)])
    p = replace(p, p0=p.p_eq)
    r = simulate(p)
    sel = (r.V > p.v_spring * 1.02) & (r.V < p.v_max - 1e-9)
    slope = float(np.polyfit(r.V[sel], r.P[sel], 1)[0])
    P_top = p.p_eq + p.beta * (p.v_max - p.v_spring)
    W_trap = float(np.sum(0.5 * (r.P[1:] + r.P[:-1]) * np.diff(r.V)))
    rows += [
        _row("Spring: dP/dV in spring region = k/A^2 [kPa/m3]", slope, p.beta, 5e-3),
        _row("Spring: P = P_eq + k(x-x_s)/A on every spring-region sample (max rel. dev.)",
             float(np.max(np.abs(r.P[sel] - (p.p_eq + p.beta*(r.V[sel]-p.v_spring)))/P_top)), 0.0,
             1e-6, "piston force balance with spring", relative=False),
        _row("Spring: piston reaches the top stop (V_final = V_max) [m3]", float(r.V[-1]), p.v_max, 1e-9),
        _row("Spring: model W vs trapezoid integral of P dV [kJ]", r.W[-1], W_trap, 5e-3),
        _row("Spring: energy balance closes [kJ]", float(np.abs(r.energy_error).max()), 0.0, 1e-9,
             relative=False)]
    base = PistonParams(p0=200.0, t0=300.0, v0=0.02, f_applied=3000.0, f_friction=400.0,
                        schedule=[(2.0, 6.0), (-2.0, 4.0)])
    a, b = simulate(base), simulate(replace(base, k_spring=1e-9, x_spring=0.5))
    rows.append(_row("Spring k -> 0 reproduces the no-spring result (max rel. diff)",
                     float(max(abs(a.T[-1]-b.T[-1])/a.T[-1], abs(a.V[-1]-b.V[-1])/a.V[-1])),
                     0.0, 1e-6, relative=False))
    rng = np.random.default_rng(7)
    worst = 0.0
    for _ in range(200):
        area = rng.uniform(0.02, 0.1); x_min, x_max = rng.uniform(0.1, 0.3), rng.uniform(0.7, 1.4)
        q = PistonParams(p0=rng.uniform(80, 400), t0=rng.uniform(250, 500),
                         v0=area*rng.uniform(x_min, x_max), area=area, x_min=x_min, x_max=x_max,
                         m_piston=rng.uniform(0, 40), f_applied=rng.uniform(0, 8000),
                         f_friction=rng.uniform(0, 1500), k_spring=rng.uniform(2000, 60000),
                         x_spring=rng.uniform(x_min, x_max),
                         schedule=[(rng.uniform(-3, 5), rng.uniform(1, 8)) for _ in range(3)])
        worst = max(worst, float(np.abs(simulate(q, dt=0.1).energy_error).max()))
    rows.append(_row("Spring: energy balance, worst of 200 random spring runs [kJ]", worst, 0.0, 1e-9,
                     relative=False))
    return rows


def check_polytropic():
    from polytropic import PolyParams, simulate_poly, end_state, process_family
    rows = []
    pp = PolyParams(p1=400.0, t1=400.0, v1=0.01, ratio=2.0)
    m = pp.mass
    iso = end_state(PolyParams(**{**pp.__dict__, "n": 1.0}))
    isb = end_state(PolyParams(**{**pp.__dict__, "n": 0.0}))
    ise = end_state(PolyParams(**{**pp.__dict__, "n": 1.4}))
    from thermo import GAMMA
    gam = end_state(PolyParams(**{**pp.__dict__, "n": GAMMA}))
    rows += [
        _row("Polytropic n=1: T2 = T1 (isothermal)", iso["T2"], 400.0, 1e-12),
        _row("Polytropic n=1: Q = W = P1V1 ln(V2/V1) [kJ]", iso["Q"], 4.0*np.log(2.0), 1e-12),
        _row("Polytropic n=0: W = P (V2-V1) [kJ]", isb["W"], 400.0*0.01, 1e-12),
        _row("Polytropic n=0: Q = m cp dT [kJ]", isb["Q"], m*CP_AIR*(isb["T2"]-400.0), 1e-12),
        _row("Polytropic n=gamma: Q = 0 (adiabatic) [kJ]", gam["Q"], 0.0, 1e-12, relative=False),
        _row("Polytropic n=gamma: T2/T1 = (V1/V2)^(gamma-1)", gam["T2"]/400.0, 0.5**(GAMMA-1), 1e-12),
    ]
    q_cn = end_state(PolyParams(**{**pp.__dict__, "n": 1.25}))
    rows.append(_row("Polytropic: Q = m c_n dT with c_n = cv(n-g)/(n-1) [kJ]", q_cn["Q"],
                     m*q_cn["c_n"]*(q_cn["T2"]-400.0), 1e-12))
    worst, wtrap = 0.0, 0.0
    for n in (-0.5, 0.0, 0.7, 1.0, 1.2, 1.4, 2.0, 3.0):
        for ratio in (0.4, 2.5):
            r = simulate_poly(PolyParams(n=n, ratio=ratio))
            worst = max(worst, float(np.abs(r.energy_error).max()))
            wt = float(np.sum(0.5*(r.P[1:]+r.P[:-1])*np.diff(r.V)))
            wtrap = max(wtrap, abs(wt-r.W[-1])/max(abs(r.W[-1]), 1e-9))
    rows += [_row("Polytropic: energy balance, 16 (n, ratio) combinations [kJ]", worst, 0.0, 1e-9,
                  relative=False),
             _row("Polytropic: closed-form W vs trapezoid of P dV (max rel. diff)", wtrap, 0.0, 5e-4,
                  relative=False)]
    rows.append(_row("Polytropic: isochoric W = 0 [kJ]",
                     end_state(PolyParams(n=float("inf"), ratio=1.5))["W"], 0.0, 1e-12, relative=False))
    return rows


def check_irrigation():
    try:
        from irrigation import check_irrigation_engine
    except ImportError:
        return []
    return check_irrigation_engine(_row)


def check_real_device():
    """Gas choice, heat loss, leakage and safety limits (the 'real device' extensions)."""
    from thermo import GASES
    rows = []
    # 1. every gas: isobaric W/Q = R/cp and isochoric dT = Q/(m cv), with that gas's own properties
    worst_w, worst_v = 0.0, 0.0
    for g, (R, cv) in GASES.items():
        cp = cv + R
        p = PistonParams(p0=205.249, t0=300.0, v0=0.02, gas=g, f_applied=5000.0, x_max=1.0, schedule=[(0.5, 2.0)])
        r = simulate(p, dt=0.1)
        worst_w = max(worst_w, abs(r.W[-1] / r.Q[-1] - R / cp))
        q = PistonParams(p0=400.0, t0=300.0, v0=0.02, gas=g, f_applied=20000.0, f_friction=10000.0, schedule=[(0.5, 1.0)])
        rq = simulate(q, dt=0.1)
        worst_v = max(worst_v, abs((rq.T[-1] - 300.0) - 0.5 / (q.mass * cv)) / (0.5 / (q.mass * cv)))
    rows += [_row(f"All {len(GASES)} gases: isobaric W/Q = R/cp (worst error)", worst_w, 0.0, 1e-9, relative=False),
             _row(f"All {len(GASES)} gases: isochoric dT = Q/(m cv) (worst rel. error)", worst_v, 0.0, 1e-9,
                  relative=False)]
    # 2. heat loss on the upper stop vs the exact exponential solution
    base = PistonParams(p0=300.0, t0=300.0, v0=0.03, area=0.05, x_min=0.2, x_max=0.6, f_applied=5000.0,
                        insulation=0.5, t_amb=300.0, schedule=[(1.0, 20.0)])
    r = simulate(base, dt=0.05)
    m, UA = base.mass, base.ua
    Tss = 300.0 + 1.0 / UA
    T_exact = Tss + (300.0 - Tss) * np.exp(-UA * 20.0 / (m * CV_AIR))
    rows.append(_row("Heat loss (piston on stop): T(20 s) vs exact exponential [K]", float(r.T[-1]), float(T_exact), 1e-4))
    r2 = simulate(base, dt=0.005)
    rows.append(_row("Heat loss: result changes little when dt shrinks 10x (rel. diff)", float(r.T[-1]),
                     float(r2.T[-1]), 1e-5))
    rows.append(_row("Heat loss: Q_heater - Q_loss = net Q to the gas [kJ]", float(r.Q_heater[-1] - r.Q_loss[-1]),
                     float(r.Q[-1]), 1e-12, relative=False))
    # 3. leakage with the piston held: T stays constant, mass follows dm/dt = -lam m (P - Patm)/100
    lk = PistonParams(p0=600.0, t0=300.0, v0=0.03, area=0.05, x_min=0.2, x_max=0.6, f_applied=5000.0,
                      leak=0.03, schedule=[(0.0, 2.0)])
    rl = simulate(lk, dt=0.002)
    m_, V_, T_ = lk.mass, lk.v0, lk.t0
    n = 20000; h = 2.0 / n
    f = lambda mm: -lk.leak * mm * (mm * 0.287 * T_ / V_ - lk.p_atm) / 100.0
    for _ in range(n):                                    # RK4 reference
        k1 = f(m_); k2 = f(m_ + h / 2 * k1); k3 = f(m_ + h / 2 * k2); k4 = f(m_ + h * k3)
        m_ += h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    rows += [_row("Leak (piston held): gas temperature stays constant [K]", float(rl.T[-1]), 300.0, 1e-9),
             _row("Leak (piston held): remaining mass vs RK4 reference [kg]", float(rl.m_hist[-1]), float(m_), 2e-3,
                  "first-order in dt; dt = 0.002 s here")]
    # 4. energy balance Q - W - E_leak = dU over random real-device runs
    rng = np.random.default_rng(7)
    worst, worst_gas = 0.0, 0.0
    names = list(GASES)
    for _ in range(200):
        area = rng.uniform(0.02, 0.1); x_min, x_max = rng.uniform(0.1, 0.3), rng.uniform(0.6, 1.2)
        q = PistonParams(p0=rng.uniform(80, 500), t0=rng.uniform(250, 600), v0=area * rng.uniform(x_min, x_max),
                         area=area, x_min=x_min, x_max=x_max, m_piston=rng.uniform(0, 80),
                         f_applied=rng.uniform(0, 30000), f_friction=rng.uniform(0, 3000),
                         gas=names[rng.integers(len(names))], t_amb=rng.uniform(250, 350),
                         insulation=rng.uniform(0, 1), leak=rng.uniform(0, 0.08),
                         schedule=[(rng.uniform(-3, 5), rng.uniform(1, 8)) for _ in range(3)])
        rr = simulate(q, dt=0.1)
        worst = max(worst, float(np.abs(rr.energy_error).max())); worst_gas = max(worst_gas, float(rr.gas_law_residual.max()))
    rows += [_row("Real device: Q - W - E_leak = dU, worst of 200 random runs (any gas, loss, leak) [kJ]", worst, 0.0, 1e-9,
                  "closes to round-off", relative=False),
             _row("Real device: ideal gas PV = mRT with the falling mass, worst residual", worst_gas, 0.0, 1e-12,
                  relative=False)]
    # 5. safety limit ends the run at the first sample above the limit
    sf = PistonParams(p0=450.0, t0=700.0, v0=0.03, area=0.05, x_min=0.2, x_max=0.6, f_applied=5000.0,
                      p_safe=520.0, schedule=[(1.0, 10.0)])
    rs = simulate(sf, dt=0.05)
    rows.append(_row("Safety limit: run aborted with an event when P > 520 kPa", float(rs.failed and len(rs.events) == 1), 1.0, 0.0,
                     relative=False))
    rows.append(_row("Safety limit: pressure just before the abort is below the limit [kPa]", float(rs.P[-2] < 520.0 <= rs.P[-1]), 1.0, 0.0,
                     relative=False))
    return rows


def check_missions():
    import missions
    rows = []
    scores = {}
    for k in missions.MISSIONS:
        ev = missions.run_reference(k)
        scores[k] = (ev["passed"], ev["score"])
    n_ok = sum(1 for p, _ in scores.values() if p)
    rows.append(_row(f"Missions: reference solution passes every requirement ({len(scores)} missions)",
                     float(n_ok), float(len(scores)), 0.0, "min score " + f"{min(s for _, s in scores.values()):.0f}",
                     relative=False))
    return rows


def run_all():
    rows = []
    for f in (check_energy_and_mass, check_quiz_problem_5, check_quiz_problem_4_pressure,
              check_analytic_processes, check_piston_force_balance,
              check_initial_consistency, check_step_independence,
              check_spring, check_polytropic, check_irrigation, check_real_device, check_missions):
        rows += f()
    return rows


if __name__ == "__main__":
    rows = run_all()
    w = max(len(r["name"]) for r in rows)
    print(f"{'Check'.ljust(w)} | {'computed':>13} | {'expected':>13} | {'error':>9} | result")
    print("-" * (w + 52))
    for r in rows:
        print(f"{r['name'].ljust(w)} | {r['computed']:13.6g} | {r['expected']:13.6g} | "
              f"{r['error']:9.2e} | {'PASS' if r['passed'] else 'FAIL'}")
    n_pass = sum(r["passed"] for r in rows)
    print(f"\n{n_pass}/{len(rows)} checks passed")
