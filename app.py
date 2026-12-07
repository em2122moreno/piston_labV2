"""
app.py -- Piston Lab: an interactive thermodynamics virtual laboratory (AME 310).

Run locally:   streamlit run app.py

Architecture (as required by the project handout):
    thermo.py       physics only (First Law, ideal gas, piston force balance)
    validation.py   conservation + hand-calculation checks
    polytropic.py   polytropic processes P V^n = const (closed form + First Law)
    irrigation.py   real-world application: solar-heated gas cylinder as a hydraulic press
    missions.py     mission definitions + engineering-based scoring
    dashboard_html.py  browser-side animated dashboard (canvas piston, live charts, energy bars)
    app.py          this file: user-interface controls ONLY
"""
import streamlit as st
import streamlit.components.v1 as components

from thermo import PistonParams, simulate, check_params, R_AIR, CV_AIR, CP_AIR, T_CP_LIMIT, GASES, UA_MAX
import numpy as np
import dashboard_html
import irrigation
import irrigation_html
import missions
import polytropic
import validation

st.set_page_config(page_title="Piston Lab", page_icon="🧪", layout="wide")

MODES = ["Main Menu", "Mission Mode", "Free Play", "Polytropic Lab", "Real-World: Solar Irrigator",
         "Comparison Mode", "Model & Validation"]
if "mode" not in st.session_state:
    st.session_state["mode"] = MODES[0]


def go(mode):
    """Button callback: jump to another page (callbacks may set widget state)."""
    st.session_state["mode"] = mode


st.sidebar.title("🧪 Piston Lab")
st.sidebar.radio("Go to", MODES, key="mode")
st.sidebar.caption("AME 310 - Closed-system piston-cylinder virtual laboratory.")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def sample_dt(p: PistonParams):
    """Sampling step only (the physics is exact for any step)."""
    total = sum(d for _, d in p.schedule) or 1.0
    return max(0.02, total / 300.0)


def param_inputs(prefix, d: PistonParams):
    """Widgets for every adjustable parameter. Returns a PistonParams."""
    with st.expander("Cylinder geometry and stops", expanded=False):
        area = st.number_input("Piston area [m²]", 0.005, 1.0, d.area, 0.005, format="%.3f", key=f"{prefix}_area")
        x_min = st.number_input("Lower stop height [m]", 0.01, 5.0, d.x_min, 0.05, key=f"{prefix}_xmin")
        x_max = st.number_input("Upper stop height [m]", 0.02, 10.0, d.x_max, 0.05, key=f"{prefix}_xmax")
    with st.expander("Loading on the piston", expanded=True):
        p_atm = st.number_input("Atmospheric pressure [kPa]", 0.0, 500.0, d.p_atm, 1.0, key=f"{prefix}_patm")
        m_pis = st.number_input("Piston mass [kg]", 0.0, 500.0, d.m_piston, 5.0, key=f"{prefix}_mp")
        f_app = st.number_input("Applied downward load: weights on the piston [N]", 0.0, 100000.0, d.f_applied, 500.0, key=f"{prefix}_fapp")
        f_fr = st.number_input("Piston friction force [N]", 0.0, 20000.0, d.f_friction, 50.0, key=f"{prefix}_ffr")
    with st.expander("Spring above the piston (optional)", expanded=d.k_spring > 0):
        use_sp = st.checkbox("Add a linear spring", value=d.k_spring > 0, key=f"{prefix}_usesp")
        k_sp = st.number_input("Spring stiffness k [N/m]", 100.0, 500000.0, float(d.k_spring or 20000.0), 1000.0,
                               key=f"{prefix}_ksp", disabled=not use_sp)
        x_sp = st.number_input("Piston height where the spring engages [m]", 0.01, 10.0, float(d.x_spring), 0.05,
                               key=f"{prefix}_xsp", disabled=not use_sp)
        if use_sp:
            st.caption("Above that height the spring adds k·(x − x_s)/A to the resisting pressure.")
    k_sp = k_sp if use_sp else 0.0
    with st.expander("Working gas, insulation and leakage", expanded=False):
        gas = st.selectbox("Working gas", list(GASES), index=list(GASES).index(d.gas), key=f"{prefix}_gas")
        t_amb = st.number_input("Ambient temperature [K]", 200.0, 400.0, float(d.t_amb), 5.0, key=f"{prefix}_tamb")
        ins = st.slider("Insulation quality [%] (100 = perfect, 0 = bare metal)", 0, 100,
                        int(round(d.insulation * 100)), 5, key=f"{prefix}_ins")
        leak = st.slider("Seal leakage [% of the gas lost per second, per 100 kPa gauge]", 0.0, 10.0,
                         float(d.leak * 100), 0.5, key=f"{prefix}_leak")
        st.caption(f"Heat loss = UA·(T − T_ambient) with UA = {UA_MAX * (1 - ins / 100):.4f} kW/K. "
                   "Leaked gas carries its internal energy out of the cylinder.")
    with st.expander("Safety limits (consequences)", expanded=False):
        use_lim = st.checkbox("Enable cylinder safety limits", value=d.p_safe > 0, key=f"{prefix}_uselim")
        p_safe = st.number_input("Maximum safe pressure [kPa]", 100.0, 20000.0, float(d.p_safe or 1500.0), 50.0,
                                 key=f"{prefix}_psafe", disabled=not use_lim)
        t_safe = st.number_input("Maximum safe gas temperature [K]", 300.0, 3000.0, float(d.t_safe or 1200.0), 50.0,
                                 key=f"{prefix}_tsafe", disabled=not use_lim)
        st.caption("If a limit is exceeded the relief valve opens (pressure) or the seals fail "
                   "(temperature) and the run is aborted.")
    probe = PistonParams(area=area, x_min=x_min, x_max=x_max, p_atm=p_atm, m_piston=m_pis,
                         f_applied=f_app, f_friction=f_fr, k_spring=k_sp, x_spring=x_sp)
    with st.expander("Initial state of the gas", expanded=True):
        t0 = st.number_input("Initial temperature [K]", 100.0, 1500.0, d.t0, 10.0, key=f"{prefix}_t0")
        x0 = st.number_input("Initial piston height [m]", 0.01, 10.0, d.v0 / d.area, 0.05, key=f"{prefix}_x0")
        if st.checkbox("Start in equilibrium with the load", value=False, key=f"{prefix}_eq"):
            p0 = probe.p_eq + probe.beta * max(0.0, area * x0 - probe.v_spring)
            st.caption(f"Initial pressure set to {p0:.1f} kPa (load + spring pressure).")
        else:
            p0 = st.number_input("Initial pressure [kPa]", 1.0, 5000.0, d.p0, 10.0, key=f"{prefix}_p0")
    with st.expander("Heat schedule (up to 3 phases)", expanded=True):
        sched = []
        for k in range(3):
            c1, c2 = st.columns(2)
            default_p, default_d = (d.schedule[k] if k < len(d.schedule) else (0.0, 0.0))
            pw = c1.number_input(f"Phase {k+1} power [kW] (negative = cooling)", -20.0, 20.0, float(default_p), 0.5, key=f"{prefix}_pw{k}")
            du = c2.number_input(f"Phase {k+1} time [s]", 0.0, 600.0, float(default_d), 0.5, key=f"{prefix}_du{k}")
            if du > 0:
                sched.append((pw, du))
    return PistonParams(p0=p0, t0=t0, v0=area * x0, area=area, x_min=x_min, x_max=x_max,
                        p_atm=p_atm, m_piston=m_pis, f_applied=f_app, f_friction=f_fr,
                        k_spring=k_sp, x_spring=x_sp, gas=gas, t_amb=t_amb, insulation=ins / 100.0,
                        leak=leak / 100.0, p_safe=p_safe if use_lim else 0.0, t_safe=t_safe if use_lim else 0.0,
                        schedule=sched or [(0.0, 1.0)])


def operating_warnings(res, p_limit=None):
    out = list(res.notes) + [f"🚨 {e[2]}" for e in getattr(res, "events", [])]
    if res.T.max() > T_CP_LIMIT:
        out.append(f"Peak temperature {res.T.max():.0f} K exceeds {T_CP_LIMIT:.0f} K: the constant "
                   "specific-heat assumption becomes inaccurate.")
    if p_limit and res.P.max() > p_limit:
        out.append(f"Peak pressure {res.P.max():.0f} kPa exceeds the vessel rating of {p_limit:.0f} kPa.")
    return out


def summary_rows(res):
    return {
        "Final pressure [kPa]": res.P[-1], "Final temperature [K]": res.T[-1],
        "Final volume [m³]": res.V[-1], "Peak pressure [kPa]": res.P.max(),
        "Peak temperature [K]": res.T.max(), "Heater energy [kJ]": res.Q_heater[-1],
        "Heat lost to ambient [kJ]": res.Q_loss[-1], "Net heat added to gas Q [kJ]": res.Q[-1],
        "Boundary work W [kJ]": res.W[-1], "ΔU [kJ]": res.U[-1] - res.U_init,
        "Friction heat dissipated [kJ]": res.E_fric[-1],
        "Gas lost through the leak [%]": 100.0 * (1.0 - res.m_hist[-1] / res.m_hist[0]),
        "Energy carried out by leaked gas [kJ]": res.E_leak[-1],
        "W / Q (net heat)": (res.W[-1] / res.Q[-1]) if abs(res.Q[-1]) > 1e-12 else float("nan"),
        "Max |energy balance error| [kJ]": float(abs(res.energy_error).max()),
    }


def show_dashboard(*cases):
    """Hand finished results to the browser: it animates them itself (smooth, no server round-trips)."""
    html = dashboard_html.render_html(list(cases))
    components.html(html, height=dashboard_html.height_for(len(cases)), scrolling=False)


# ---------------------------------------------------------------------------
# pages
# ---------------------------------------------------------------------------
def page_menu():
    st.title("🧪 Piston Lab")
    st.subheader("A virtual thermodynamics laboratory: closed-system piston-cylinder")
    st.write(
        "A fixed mass of gas sits under a loaded piston with mechanical stops, friction and an optional "
        "spring. Choose the gas, the insulation and the leak rate, heat it, cool it, change the load, "
        "and watch pressure, temperature, volume, work and energy flow respond. Exceed a safety limit "
        "and the run is aborted. The simulation is the engine, the interface is the laboratory, and the "
        "missions are the game.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("### 🎯 Mission Mode")
        st.write("Nine missions with time limits, medals and emergencies (stuck heater, damaged "
                 "insulation, leaking seal), scored on engineering criteria.")
        st.button("Start missions", on_click=go, args=("Mission Mode",), use_container_width=True)
    with c2:
        st.markdown("### 🔧 Free Play")
        st.write("Change every parameter (including a spring), run simulations, investigate the system.")
        st.button("Open free play", on_click=go, args=("Free Play",), use_container_width=True)
    with c3:
        st.markdown("### 📈 Polytropic Lab")
        st.write("Choose the exponent n in P·Vⁿ = const and compare isobaric, isothermal, isentropic "
                 "and isochoric processes.")
        st.button("Open polytropic lab", on_click=go, args=("Polytropic Lab",), use_container_width=True)
    c4, c5, c6 = st.columns(3)
    with c4:
        st.markdown("### 🌱 Real-World: Solar Irrigator")
        st.write("A sun-heated gas cylinder drives a syringe like a hydraulic press and waters two plants.")
        st.button("Open the irrigator", on_click=go, args=("Real-World: Solar Irrigator",), use_container_width=True)
    with c5:
        st.markdown("### ⚖️ Comparison Mode")
        st.write("Run two cases side by side and compare pressure, temperature, volume, work, and heat.")
        st.button("Compare two cases", on_click=go, args=("Comparison Mode",), use_container_width=True)
    with c6:
        st.markdown("### 📐 Model & Validation")
        st.write("Assumptions, governing equations, and the full table of validation checks.")
        st.button("Assumptions and validation →", on_click=go, args=("Model & Validation",), use_container_width=True)
    st.divider()
    st.markdown("**Governing equations:** First Law Q − W = ΔU, ideal gas PV = mRT, "
                "U = m·cv·T, piston force balance P = P_atm + (m_p·g + F)/A ± F_friction/A "
                "(+ k(x − x_s)/A with a spring), polytropic P·Vⁿ = const.")


def page_free_play():
    st.header("🔧 Free Play")
    left, right = st.columns([1, 3])
    with left:
        base = PistonParams(p0=200.0, t0=300.0, v0=0.02, schedule=[(2.0, 10.0)], p_safe=1500.0, t_safe=1200.0)
        p = param_inputs("fp", base)
    with right:
        errors, warns = check_params(p)
        if errors:
            for e in errors:
                st.error(e)
            return
        for w in warns:
            st.warning(w)
        res = simulate(p, dt=sample_dt(p))
        for w in operating_warnings(res):
            st.warning(w)
        show_dashboard(("A", res))
        st.subheader("Run summary")
        st.dataframe([{"Quantity": k, "Value": float(v)} for k, v in summary_rows(res).items()],
                     hide_index=True, use_container_width=True)
        _data_tools(res, "fp")
        st.caption(f"Mass of {p.gas}: {res.mass:.4f} kg  |  load pressure P_eq = {p.p_eq:.1f} kPa  |  "
                   f"release band {p.p_dn:.1f}–{p.p_up:.1f} kPa")


def _data_tools(res, key):
    """Data table and CSV download of the run (like the data-logging panel of a lab apparatus)."""
    import csv, io
    n = len(res.t)
    m = res.m_hist if getattr(res, "m_hist", None) is not None else [res.mass] * n
    qh = res.Q_heater if getattr(res, "Q_heater", None) is not None else res.Q
    ql = res.Q_loss if getattr(res, "Q_loss", None) is not None else [0.0] * n
    cols = ["time [s]", "pressure [kPa]", "temperature [K]", "volume [m3]", "piston height [m]", "internal energy U [kJ]",
            "net heat Q [kJ]", "work W [kJ]", "heater energy [kJ]", "heat lost [kJ]", "gas mass [kg]"]
    rows = [[float(x[i]) for x in (res.t, res.P, res.T, res.V, res.x, res.U, res.Q, res.W, qh, ql, m)] for i in range(n)]
    with st.expander("Data table and download (CSV)"):
        step = max(1, n // 200)
        st.dataframe([dict(zip(cols, r)) for r in rows[::step]], hide_index=True, use_container_width=True)
        buf = io.StringIO()
        w = csv.writer(buf); w.writerow(cols); w.writerows(rows)
        st.download_button("Download full run data (CSV)", buf.getvalue(), file_name="piston_lab_run.csv",
                           mime="text/csv", key=f"dl_{key}")


def _medal(ev):
    """Reward tier from the engineering score (only if every requirement was met)."""
    if not ev["passed"]:
        return "no medal yet (requirements not met)"
    s = ev["score"]
    return "🥇 Gold (score ≥ 90)" if s >= 90 else "🥈 Silver (score ≥ 75)" if s >= 75 else "🥉 Bronze (mission complete)"


def _record(key, ev):
    """Remember the best result per mission for the sidebar progress panel."""
    best = st.session_state.setdefault("best", {})
    best[key] = max(best.get(key, 0.0), ev["score"] if ev["passed"] else 0.0)


def _sidebar_progress():
    best = st.session_state.get("best", {})
    st.sidebar.divider()
    st.sidebar.subheader("🏅 Mission rewards")
    for k, Mi in missions.MISSIONS.items():
        s = best.get(k)
        medal = "–" if not s else ("🥇" if s >= 90 else "🥈" if s >= 75 else "🥉")
        st.sidebar.write(f"{medal}  {Mi.title.split(' - ')[0]}" + (f": {s:.0f}" if s else ""))
    st.sidebar.caption(f"Lab credits (sum of best scores): {sum(best.values()):.0f}")


def _feedback(ev, warn_res=None):
    st.subheader("Performance feedback")
    cols = st.columns([2, 1])
    with cols[0]:
        for label, value, ok in ev["checks"]:
            (st.success if ok else st.error)(f"{'✓' if ok else '✗'}  {label}  →  {value}")
        for w in (operating_warnings(warn_res) if warn_res is not None else []):
            st.warning(w)
        if ev["info"]:
            st.caption(ev["info"])
    with cols[1]:
        st.metric("Engineering score", f"{ev['score']:.0f} / 100",
                  "MISSION COMPLETE" if ev["passed"] else "requirements not met")
        st.markdown(f"**Reward: {_medal(ev)}**")
        st.caption("Score = target accuracy / efficiency vs theoretical limit + limits met + "
                   f"energy balance closes (error {ev['energy_error']:.0e} kJ). Capped below 50 if a "
                   "requirement fails.")
    with st.expander("Score breakdown"):
        st.dataframe([{"Component": k, "Points": round(v, 1)} for k, v in ev["breakdown"].items()],
                     hide_index=True, use_container_width=True)


def page_missions():
    st.header("🎯 Mission Mode")
    key = st.selectbox("Choose a mission", list(missions.MISSIONS),
                       format_func=lambda k: missions.MISSIONS[k].title)
    M = missions.MISSIONS[key]
    st.info(M.story)
    st.markdown(f"**Objective:** {M.objective}")
    if M.tlimit:
        st.markdown(f"**⏱ Time limit:** {M.tlimit:.0f} s of simulated time" + ("  |  🚨 EMERGENCY mission" if M.emergency else ""))
    with st.expander("Need a hint?"):
        st.write(M.hint)
    left, right = st.columns([1, 3])
    if M.kind in ("heat", "spring"):
        with left:
            st.markdown("**Your controls**")
            k = None
            if M.kind == "heat":
                f = (st.slider("Load on the piston [N]", 0, 30000, int(M.base.f_applied), 250, key=f"m_{key}_f")
                 if "f_applied" in M.controls else None)
            else:
                f = None
                k = st.slider("Spring stiffness k [N/m]", 2000, 60000, int(M.base.k_spring), 1000, key=f"m_{key}_k")
            pw0, du0 = M.base.schedule[0]
            if M.pw_default is not None:
                pw0, du0 = M.pw_default, M.du_default
            pw = st.slider(M.pw_label, float(M.pw_range[0]), float(M.pw_range[1]), float(pw0), M.pw_step, key=f"m_{key}_pw")
            du = st.slider("Time [s]", float(M.du_range[0]), float(M.du_range[1]), float(du0), M.du_step, key=f"m_{key}_du")
            pb = missions.build_params(M, f, pw, du, k)
            st.caption(f"{pb.gas} mass {pb.mass:.4f} kg | start: {pb.v0 / pb.area:.2f} m height, "
                       f"{pb.p0:.0f} kPa, {pb.t0:.0f} K | upper stop at {pb.x_max:.2f} m")
            if pb.insulation < 1.0 or pb.leak > 0 or pb.p_safe > 0:
                st.caption(f"Conditions: insulation {pb.insulation * 100:.0f} %, ambient {pb.t_amb:.0f} K, "
                           f"leak {pb.leak * 100:.1f} %/s per 100 kPa, safety limits "
                           f"{pb.p_safe:.0f} kPa / {pb.t_safe:.0f} K.")
        p = missions.build_params(M, f, pw, du, k)
        errors, _ = check_params(p)
        if errors:
            st.error(" ".join(errors))
            return
        res = simulate(p, dt=sample_dt(p))
        with right:
            show_dashboard(("A", res))
        ev = missions.evaluate(M, res)
        _record(key, ev)
        _feedback(ev, res)
        _data_tools(res, f"m_{key}")
    elif M.kind == "poly":
        with left:
            st.markdown("**Your control**")
            n = st.slider("Polytropic exponent n", 0.0, 2.0, 1.30, 0.01, key=f"m_{key}_n")
            st.caption(f"Start: {M.base.p1:.0f} kPa, {M.base.t1:.0f} K, {M.base.v1:.3f} m³; "
                       f"expand to {M.base.ratio:.0f}× the volume (upper stop).")
        res = polytropic.simulate_poly(polytropic.PolyParams(**{**M.base.__dict__, "n": n}))
        with right:
            show_dashboard(("A", res))
        ev = missions.evaluate(M, res)
        _record(key, ev)
        _feedback(ev, res)
    else:  # irrigation
        with left:
            st.markdown("**Your design**")
            A = st.slider("Collector area [m²]", 0.1, 2.0, 0.5, 0.05, key=f"m_{key}_A")
            bore = st.slider("Syringe plunger diameter [cm]", 4.0, 14.0, 10.0, 0.5, key=f"m_{key}_b")
            sp = st.slider("Share of water to the tomato [%]", 0, 100, 60, 1, key=f"m_{key}_s")
            d = irrigation.IrrigationDesign(A, bore, sp / 100.0)
            st.caption(f"Syringe capacity {d.capacity_l:.2f} L | hydraulic ratio A_w/A_g = {d.ratio:.2f}")
        run = irrigation.run(d)
        with right:
            components.html(irrigation_html.render_html(run), height=irrigation_html.HEIGHT, scrolling=False)
        ev = irrigation.evaluate_run(run)
        _record(key, ev)
        _feedback(ev, run.res)


def page_compare():
    st.header("⚖️ Comparison Mode")
    st.caption("Case A has a light load (piston floats: constant pressure). Case B has a heavy load "
               "(piston held: constant volume until the load pressure is reached).")
    a_col, b_col = st.columns(2)
    defA = PistonParams(p0=200.0, t0=300.0, v0=0.01, f_applied=5000.0, schedule=[(2.0, 4.0)], p_safe=1500.0, t_safe=1200.0)
    defB = PistonParams(p0=200.0, t0=300.0, v0=0.01, f_applied=20000.0, schedule=[(2.0, 4.0)], p_safe=1500.0, t_safe=1200.0)
    with a_col:
        st.subheader("Case A")
        pA = param_inputs("cmpA", defA)
    with b_col:
        st.subheader("Case B")
        pB = param_inputs("cmpB", defB)
    bad = False
    for tag, p in (("A", pA), ("B", pB)):
        errors, warns = check_params(p)
        for e in errors:
            st.error(f"Case {tag}: {e}")
        bad = bad or bool(errors)
    if bad:
        return
    rA, rB = simulate(pA, dt=sample_dt(pA)), simulate(pB, dt=sample_dt(pB))
    show_dashboard(("A", rA), ("B", rB))
    sA, sB = summary_rows(rA), summary_rows(rB)
    st.subheader("Differences")
    st.dataframe([{"Quantity": k, "Case A": float(sA[k]), "Case B": float(sB[k]),
                   "B − A": float(sB[k] - sA[k])} for k in sA],
                 hide_index=True, use_container_width=True)


PRESETS = {"Isobaric (n = 0)": 0.0, "Isothermal (n = 1)": 1.0, "Isentropic (n = γ = 1.4)": 1.4,
           "Isochoric (n → ∞)": float("inf"), "Custom n": None}


def page_poly():
    st.header("📈 Polytropic Lab")
    st.caption("The gas follows P·Vⁿ = constant while an outside mechanism moves the piston. "
               "The First Law then tells you how much heat must flow.")
    left, right = st.columns([1, 3])
    with left:
        choice = st.radio("Process", list(PRESETS), index=4, key="poly_choice")
        n = PRESETS[choice]
        if n is None:
            n = st.slider("Polytropic exponent n", -1.0, 4.0, 1.3, 0.05, key="poly_n")
        p1 = st.number_input("Initial pressure [kPa]", 50.0, 3000.0, 400.0, 50.0, key="poly_p1")
        t1 = st.number_input("Initial temperature [K]", 200.0, 800.0, 400.0, 10.0, key="poly_t1")
        v1 = st.number_input("Initial volume [m³]", 0.001, 0.2, 0.010, 0.001, format="%.3f", key="poly_v1")
        ratio = st.slider("Final / initial " + ("pressure" if not np.isfinite(n) else "volume"),
                          0.25, 5.0, 3.0 if np.isfinite(n) else 2.0, 0.05, key="poly_ratio")
        dur = st.slider("Animation time [s]", 3.0, 20.0, 8.0, 1.0, key="poly_dur")
    pp = polytropic.PolyParams(p1=p1, t1=t1, v1=v1, n=n, ratio=ratio, duration=dur)
    errs = polytropic.check_poly(pp)
    if errs:
        st.error(" ".join(errs))
        return
    res = polytropic.simulate_poly(pp)
    with right:
        show_dashboard(("A", res))
    e = polytropic.end_state(pp)
    st.subheader("This process")
    cn = e["c_n"]
    st.dataframe([{"Quantity": k, "Value": v} for k, v in {
        "Exponent n": "∞ (isochoric)" if not np.isfinite(n) else f"{n:g}",
        "Final pressure [kPa]": f"{e['P2']:.1f}", "Final volume [m³]": f"{e['V2']:.4f}",
        "Final temperature [K]": f"{e['T2']:.1f}", "Boundary work W [kJ]": f"{e['W']:.3f}",
        "ΔU [kJ]": f"{e['dU']:.3f}", "Heat Q = ΔU + W [kJ]": f"{e['Q']:.3f}  (heat {e['heat']})",
        "Polytropic specific heat cₙ [kJ/kg·K]": "∞ (isothermal)" if not np.isfinite(cn) else f"{cn:.4f}",
        "Max |energy balance error| [kJ]": f"{float(abs(res.energy_error).max()):.1e}"}.items()],
        hide_index=True, use_container_width=True)
    for w in res.notes:
        st.warning(w)
    st.subheader("Compare different processes from the same start")
    fam = polytropic.process_family(pp)
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    for f in fam:
        ax[0].plot(f["V"] * 1000, f["P"], lw=2, label=f["name"])
        ax[1].plot(f["V"] * 1000, f["T"], lw=2, label=f["name"])
    ax[0].set_xlabel("Volume [L]"); ax[0].set_ylabel("Pressure [kPa]"); ax[0].set_title("P–V diagram")
    ax[1].set_xlabel("Volume [L]"); ax[1].set_ylabel("Temperature [K]"); ax[1].set_title("T–V")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=.3); ax[1].grid(alpha=.3)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.dataframe([{"Process": f["name"], "P₂ [kPa]": round(f["P2"], 1), "T₂ [K]": round(f["T2"], 1),
                   "W [kJ]": round(f["W"], 3), "ΔU [kJ]": round(f["dU"], 3), "Q [kJ]": round(f["Q"], 3)}
                  for f in fam], hide_index=True, use_container_width=True)
    st.caption("Area under each P–V curve is the boundary work. Isobaric, isothermal and isentropic "
               "all expand to the same volume; the isochoric line shows the pressure change at fixed volume.")


def page_irrigation():
    st.header("🌱 Real-World Application: Solar Hydraulic-Press Drip Irrigator")
    st.markdown(
        "A sun-heated gas cylinder pushes a rod that drives the plunger of a water syringe. It is a "
        "**hydraulic press**: the same rod force acts on the gas piston (area A_g) and the water plunger "
        "(area A_w), so **P_water = F/A_w** and **water delivered = A_w × stroke**. A check valve lets the "
        "syringe refill from the tank without back-flow, and a split valve shares the water between two "
        "plants. The drip emitters need a gauge pressure of "
        f"{irrigation.P_DRIP:.0f} kPa, which is the load on the gas piston.")
    left, right = st.columns([1, 3])
    with left:
        st.markdown("**Design the irrigator**")
        A = st.slider("Collector area [m²]", 0.1, 2.0, 0.9, 0.05, key="irr_A")
        bore = st.slider("Syringe plunger diameter [cm]", 4.0, 14.0, 10.0, 0.5, key="irr_b")
        sp = st.slider("Share of water to the tomato [%]", 0, 100, 62, 1, key="irr_s")
        d = irrigation.IrrigationDesign(A, bore, sp / 100.0)
        st.caption(f"Syringe capacity {d.capacity_l:.2f} L | A_w/A_g = {d.ratio:.2f}")
        st.caption(f"Needs: Fern {irrigation.PLANTS[0][1]:.2f} L, Tomato {irrigation.PLANTS[1][1]:.2f} L per day (±10 %).")
    run = irrigation.run(d)
    with right:
        components.html(irrigation_html.render_html(run), height=irrigation_html.HEIGHT, scrolling=False)
    ev = irrigation.evaluate_run(run)
    c1, c2, c3, c4 = st.columns(4)
    r = run.res
    c1.metric("Water delivered", f"{run.water_l[-1]:.2f} L")
    c2.metric("Solar heat Q", f"{r.Q[-1]:.2f} kJ")
    c3.metric("Pumping work W", f"{r.W[-1]:.2f} kJ")
    c4.metric("W / Q", f"{100 * r.W[-1] / r.Q[-1]:.1f} %" if r.Q[-1] > 0 else "–")
    _feedback(ev, r)
    st.caption("Energy path: solar heat → gas internal energy + boundary work → rod work → water volume × pressure.")


@st.cache_data(show_spinner=False)
def _validation_rows():
    return validation.run_all()


def page_model():
    st.header("📐 Model, assumptions and validation")
    st.markdown("""
**Modeling assumptions**
1. Air is an ideal gas with constant specific heats (cv = 0.718, cp = 1.005, R = 0.287 kJ/kg·K).
2. Gas pressure and temperature are uniform (quasi-equilibrium).
3. Piston motion is quasi-static; piston kinetic energy is neglected.
4. Coulomb friction is dissipated in the walls, not in the gas; it widens the pressure band
   in which the piston stays stuck.
5. ΔKE and ΔPE of the gas are negligible. The ideal device has no leak and perfect insulation, so the only
   heat transfer is the user-specified rate. **Optional real-device effects** (all off by default):
   * Gas choice: air, N₂, He, Ar, CO₂ or H₂, each with its own R and cv (cp = cv + R).
   * Heat loss Q_loss = UA·(T − T_ambient)·Δt with UA = 0.010 kW/K × (1 − insulation quality).
   * Leakage dm = m · λ · (P − P_atm)/100 kPa · Δt while P > P_atm. The leaked gas leaves at the cylinder
     temperature and carries its internal energy cv·T·dm out with it (flow work neglected), so the
     energy balance becomes Q − W − E_leak = ΔU.
   * Safety limits: if P or T exceeds the limit the relief valve opens / the seals fail and the run ends.

**Governing equations**  First Law Q − W = ΔU, ideal gas PV = mRT, U = m·cv·T,
W = ∫P dV, and the piston force balance P_eq = P_atm + (m_p g + F)/A.

**Numerical method**  (ideal device) Inside each regime the process is exactly constant-volume or
constant-pressure, so the First Law integrates in closed form. Each time step is split at the
exact instant the regime changes (piston reaches a stop, or the release pressure is reached).
The result is independent of the time step, as the last validation check shows. With heat loss
switched on, each sample step uses a predictor-corrector (Heun) estimate of the loss, so the error
falls as Δt² (validated against the exact exponential solution).

**Spring-loaded piston**  A linear spring above the piston adds a resisting pressure
P_b(V) = P_eq + β (V − V_s) with β = k/A², so in the spring region P rises linearly with V.
Energy balance there is a quadratic in the end volume, solved in closed form (the physical root).

**Polytropic processes**  P·Vⁿ = C gives W = (P₂V₂ − P₁V₁)/(1 − n) (or P₁V₁ ln V₂/V₁ for n = 1) and
Q = ΔU + W = m·cₙ·ΔT with cₙ = cv (n − γ)/(n − 1). n = 0, 1, γ, ∞ are the isobaric, isothermal,
isentropic and isochoric special cases.

**Irrigator**  Hydraulic press: P_w = F/A_w, water volume = A_w·Δx. The gas side is the same
engine; the check valve makes delivered water the running maximum of the stroke.
""")
    rows = _validation_rows()
    n_pass = sum(r["passed"] for r in rows)
    st.metric("Validation checks passed", f"{n_pass} / {len(rows)}")
    st.dataframe([{"Check": r["name"], "Computed": r["computed"], "Expected": r["expected"],
                   "Error": r["error"], "Result": "PASS" if r["passed"] else "FAIL",
                   "Note": r["note"]} for r in rows],
                 hide_index=True, use_container_width=True)


PAGES = {"Main Menu": page_menu, "Mission Mode": page_missions, "Free Play": page_free_play,
         "Polytropic Lab": page_poly, "Real-World: Solar Irrigator": page_irrigation,
         "Comparison Mode": page_compare, "Model & Validation": page_model}
PAGES[st.session_state["mode"]]()
_sidebar_progress()
