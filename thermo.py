"""
thermo.py -- Thermodynamic model for the Piston Lab (closed-system piston-cylinder).

This module contains ONLY physics. It knows nothing about Streamlit or plotting,
as required by the project handout ("the thermodynamic model must be developed
separately from the graphical interface").

SYSTEM
------
A fixed mass of air (ideal gas, constant specific heats) sits under a piston.
The piston is loaded by: atmosphere + piston weight + an extra applied force.
Mechanical stops limit the piston travel (x_min, x_max). Coulomb friction acts on
the piston. Heat is added to / removed from the gas at a user-specified rate.

MODELING ASSUMPTIONS (state these in the report)
------------------------------------------------
 1. Air is an ideal gas with constant specific heats (cv, cp, R below).
 2. Gas pressure and temperature are uniform (quasi-equilibrium gas).
 3. Piston motion is quasi-static: the piston moves only when the gas pressure
    reaches the "release" pressure set by the load and friction, and then it
    moves at that constant pressure. Piston kinetic energy is neglected.
 4. Coulomb friction: friction is dissipated in the walls, NOT in the gas.
    It only widens the pressure band in which the piston stays stuck.
 5. No leakage (mass is constant), no heat loss other than the specified Qdot.
 6. Kinetic and potential energy changes of the GAS are negligible.
 7. Optional linear spring above the piston: it touches the piston at height x_spring and
    then pushes down with F = k (x - x_spring). Its force joins the force balance, so the
    resisting pressure rises linearly with volume once the spring is engaged.

GOVERNING EQUATIONS
-------------------
 First Law (stationary closed system):   Q - W = dU
 Ideal gas:                              P V = m R T
 Internal energy:                        U = m cv T      (u = 0 at 0 K)
 Boundary work:                          W = integral of P dV
 Piston force balance (floating):
        P_eq = P_atm + (m_piston*g + F_applied) / A
 With friction F_f the piston moves up when  P >= P_up = P_eq + F_f/A
 and moves down when P <= P_dn = P_eq - F_f/A.
 With a spring the resisting pressure is  P_b(V) = P_up (or P_dn) + beta*(V - V_s)  for
 V > V_s, where beta = k / (A^2 * 1000) [kPa/m3] and V_s = A*x_spring.

NUMERICAL METHOD
----------------
Within one regime the process is either constant-volume or constant-pressure, so
the First Law integrates in CLOSED FORM:
    constant volume   :  dT = Q / (m cv)
    constant pressure :  dT = Q / (m cp)       (because cp = cv + R)
The simulation splits every time step at the exact instant the regime changes
(piston reaching a stop, or pressure reaching the release pressure). Therefore the
results do not depend on the time step (verified in validation.py).

UNITS: kPa, m^3, K, kJ, kg, s, kW, N, m^2, m.
"""

from dataclasses import dataclass, field, replace
import numpy as np

# ---- Air properties (constant specific heats) -------------------------------
R_AIR = 0.287            # kJ/(kg K)
CV_AIR = 0.718           # kJ/(kg K)
CP_AIR = CV_AIR + R_AIR  # kJ/(kg K)  = 1.005, exactly cv + R
GAMMA = CP_AIR / CV_AIR
G = 9.81                 # m/s^2

# ---- Selectable ideal gases (constant specific heats near room temperature) --
# name: (R, cv) in kJ/(kg K);  cp = cv + R
GASES = {
    "Air":            (0.2870, 0.7180),
    "Nitrogen (N2)":  (0.2968, 0.7448),
    "Helium (He)":    (2.0769, 3.1156),
    "Argon (Ar)":     (0.2081, 0.3122),
    "Carbon dioxide (CO2)": (0.1889, 0.6570),
    "Hydrogen (H2)":  (4.1240, 10.183),
}
R_UNIVERSAL = 8.314      # kJ/(kmol K)
UA_MAX = 0.010           # kW/K  wall conductance of a completely UNinsulated cylinder
LEAK_MAX_FRAC = 0.5      # a single step never removes more than half of the gas

_TOL = 1e-9              # relative tolerance for "pressure equals band edge"
T_FLOOR = 50.0           # K, below this the ideal-gas / constant-cv model is invalid
T_CP_LIMIT = 1000.0      # K, above this constant specific heats become inaccurate


# ---- Inputs -----------------------------------------------------------------
@dataclass
class PistonParams:
    # Initial state of the gas
    p0: float = 200.0        # kPa
    t0: float = 300.0        # K
    v0: float = 0.020        # m^3
    # Geometry
    area: float = 0.05       # m^2  piston area
    x_min: float = 0.20      # m    lower stop (piston height above cylinder bottom)
    x_max: float = 1.00      # m    upper stop
    # Loading
    p_atm: float = 101.325   # kPa
    m_piston: float = 20.0   # kg
    f_applied: float = 5000.0  # N   extra downward force (weights on the piston)
    f_friction: float = 0.0    # N   Coulomb friction force
    # Heat schedule: list of (power_kW, duration_s). +kW heats, -kW cools.
    schedule: list = field(default_factory=lambda: [(2.0, 10.0)])
    # Optional linear spring above the piston (k = 0 means no spring)
    k_spring: float = 0.0      # N/m  spring stiffness
    x_spring: float = 0.50     # m    piston height at which the spring starts to push
    # Real-device effects (defaults = ideal device, i.e. the original model)
    gas: str = "Air"           # working gas, a key of GASES
    t_amb: float = 300.0       # K    ambient (surroundings) temperature
    insulation: float = 1.0    # 0..1 insulation quality: 1 = perfect, 0 = bare metal (UA = UA_MAX)
    leak: float = 0.0          # (fraction of the gas mass lost per second) per 100 kPa of gauge pressure
    p_safe: float = 0.0        # kPa  cylinder safety limit (0 = no limit): exceeding it ends the run
    t_safe: float = 0.0        # K    overheating limit (0 = no limit): exceeding it ends the run

    # ---- derived quantities ----
    @property
    def v_min(self): return self.area * self.x_min
    @property
    def v_max(self): return self.area * self.x_max
    @property
    def R(self):     # kJ/(kg K) gas constant of the chosen gas
        return GASES[self.gas][0]
    @property
    def cv(self):    # kJ/(kg K)
        return GASES[self.gas][1]
    @property
    def cp(self):    # kJ/(kg K)
        return GASES[self.gas][1] + GASES[self.gas][0]
    @property
    def ua(self):    # kW/K heat-loss conductance to the surroundings
        return UA_MAX * (1.0 - self.insulation)
    @property
    def mass(self):  # kg of gas, from the initial state and the ideal gas law
        return self.p0 * self.v0 / (self.R * self.t0)
    @property
    def p_eq(self):  # kPa, floating equilibrium pressure (no friction)
        return self.p_atm + (self.m_piston * G + self.f_applied) / self.area / 1000.0
    @property
    def p_up(self):  # kPa, pressure at which the piston starts to rise
        return self.p_eq + self.f_friction / self.area / 1000.0
    @property
    def p_dn(self):  # kPa, pressure at which the piston starts to fall
        return self.p_eq - self.f_friction / self.area / 1000.0
    @property
    def v_spring(self):  # m^3, volume at which the spring engages
        return self.area * self.x_spring
    @property
    def beta(self):  # kPa/m^3, slope of the spring's resisting pressure vs volume
        return self.k_spring / (self.area ** 2) / 1000.0
    def p_up_at(self, V):  # kPa, release pressure going up at volume V
        return self.p_up + self.beta * max(0.0, V - self.v_spring)
    def p_dn_at(self, V):  # kPa, release pressure going down at volume V
        return self.p_dn + self.beta * max(0.0, V - self.v_spring)


def check_params(p: PistonParams):
    """Return (errors, warnings) for physically invalid / questionable inputs."""
    errors, warns = [], []
    if p.p0 <= 0 or p.t0 <= 0 or p.v0 <= 0:
        errors.append("Initial pressure, temperature and volume must be positive.")
    if p.area <= 0 or p.x_max <= p.x_min:
        errors.append("Geometry invalid: need area > 0 and upper stop above lower stop.")
    if not errors and not (p.v_min - 1e-12 <= p.v0 <= p.v_max + 1e-12):
        errors.append(
            f"Initial volume {p.v0:.4f} m3 is outside the stop range "
            f"[{p.v_min:.4f}, {p.v_max:.4f}] m3.")
    if p.f_friction < 0 or p.m_piston < 0:
        errors.append("Friction force and piston mass cannot be negative.")
    if p.k_spring < 0:
        errors.append("Spring stiffness cannot be negative.")
    if p.gas not in GASES:
        errors.append(f"Unknown gas '{p.gas}'.")
    if not (0.0 <= p.insulation <= 1.0):
        errors.append("Insulation quality must be between 0 and 1.")
    if p.leak < 0 or p.t_amb <= 0 or p.p_safe < 0 or p.t_safe < 0:
        errors.append("Leak rate, ambient temperature and safety limits must not be negative.")
    if not errors:
        lo, hi = p.p_dn_at(p.v0), p.p_up_at(p.v0)
        if p.p0 > hi + 1e-9 or p.p0 < lo - 1e-9:
            warns.append(
                f"Initial pressure ({p.p0:.1f} kPa) is not in equilibrium with the load "
                f"({lo:.1f}-{hi:.1f} kPa). The piston is released and moves "
                "(adiabatic, irreversible) before the heat schedule starts.")
    return errors, warns


# ---- Result container -------------------------------------------------------
@dataclass
class Result:
    params: PistonParams
    mass: float
    t: np.ndarray
    P: np.ndarray        # kPa
    T: np.ndarray        # K
    V: np.ndarray        # m^3
    x: np.ndarray        # m (piston height)
    U: np.ndarray        # kJ
    Q: np.ndarray        # kJ cumulative heat added to gas
    W: np.ndarray        # kJ cumulative boundary work done BY gas
    Qdot: np.ndarray     # kW heating power at each sample
    regime: list         # text label per sample
    E_fric: np.ndarray   # kJ cumulative energy dissipated by friction
    release_work: float  # kJ work during the initial release (0 if none)
    U_init: float        # kJ internal energy of the USER'S stated initial state
    notes: list = field(default_factory=list)   # warnings, e.g. run stopped early
    kind: str = "heat"            # "heat" (load-driven run) or "poly" (polytropic path)
    n_poly: float = float("nan")  # polytropic exponent when kind == "poly"
    # ---- real-device bookkeeping (all zero / None for the ideal device) ----
    m_hist: object = None         # kg gas mass at every sample (falls if the cylinder leaks)
    Q_heater: object = None       # kJ cumulative heater energy
    Q_loss: object = None         # kJ cumulative heat lost to the surroundings
    E_leak: object = None         # kJ cumulative internal energy carried out by leaked gas
    events: list = field(default_factory=list)   # [(time_s, kind, message)] safety events
    failed: bool = False          # True if a safety limit ended the run

    # ---- diagnostics used for validation and scoring ----
    @property
    def energy_error(self):
        """(U - U_init) - (Q - W) in kJ at every sample; should be ~ 0.
        U_init is the state BEFORE any initial piston release, so the release
        work (already inside W) is balanced too."""
        leak = 0.0 if self.E_leak is None else self.E_leak
        return (self.U - self.U_init) - (self.Q - self.W - leak)

    @property
    def gas_law_residual(self):
        """|P V - m R T| / (m R T): checks ideal-gas consistency (mass conservation)."""
        m = self.mass if self.m_hist is None else self.m_hist
        R = self.params.R if hasattr(self.params, "R") else R_AIR
        return np.abs(self.P * self.V - m * R * self.T) / (m * R * self.T)


# ---- Core integration -------------------------------------------------------
def _release(p: PistonParams, m, T, V):
    """If the initial state is out of equilibrium, let the piston move
    (adiabatic, irreversible expansion/compression against the resisting
    pressure P_b). Closed form from the First Law with Q = 0:
        m cv (T2 - T1) = -P_b (V2 - V1),   V2 = m R T2 / P_b
    Returns (T, V, W_kJ)."""
    R_AIR, CV_AIR, CP_AIR = p.R, p.cv, p.cp      # properties of the chosen gas
    P = m * R_AIR * T / V
    if P > p.p_up * (1 + _TOL) and V < p.v_max * (1 - _TOL):
        Pb = p.p_up
        T2 = (CV_AIR * T + Pb * V / m) / CP_AIR
        V2 = m * R_AIR * T2 / Pb
        if V2 > p.v_max:                       # hits the upper stop
            V2 = p.v_max
            T2 = T - Pb * (V2 - V) / (m * CV_AIR)
        return T2, V2, Pb * (V2 - V)
    if P < p.p_dn * (1 - _TOL) and V > p.v_min * (1 + _TOL):
        Pb = p.p_dn
        T2 = (CV_AIR * T + Pb * V / m) / CP_AIR
        V2 = m * R_AIR * T2 / Pb
        if V2 < p.v_min:                       # hits the lower stop
            V2 = p.v_min
            T2 = T - Pb * (V2 - V) / (m * CV_AIR)
        return T2, V2, Pb * (V2 - V)
    return T, V, 0.0


def _advance(p: PistonParams, m, T, V, q):
    """Add heat q (kJ, signed) to the gas, splitting at every regime change.
    Returns (T, V, W_kJ, label_of_last_segment)."""
    R_AIR, CV_AIR, CP_AIR = p.R, p.cv, p.cp      # properties of the chosen gas
    W = 0.0
    label = "idle"
    for _ in range(10):                        # at most a few segments per step
        if abs(q) < 1e-15:
            break
        P = m * R_AIR * T / V
        if q > 0:                              # ---------------- heating
            if V >= p.v_max * (1 - _TOL):      # on the upper stop
                T += q / (m * CV_AIR); q = 0.0
                label = "Constant volume (upper stop)"
            elif P < p.p_up * (1 - _TOL):      # piston stuck: pressure builds
                T_ev = p.p_up * V / (m * R_AIR)
                q_ev = m * CV_AIR * (T_ev - T)
                if q <= q_ev:
                    T += q / (m * CV_AIR); q = 0.0
                else:
                    T, q = T_ev, q - q_ev
                label = "Constant volume (piston held)"
            else:                              # piston rising at P_up
                T_ev = p.p_up * p.v_max / (m * R_AIR)
                q_ev = m * CP_AIR * (T_ev - T)
                if q <= q_ev:
                    T_new, q = T + q / (m * CP_AIR), 0.0
                else:
                    T_new, q = T_ev, q - q_ev
                V_new = m * R_AIR * T_new / p.p_up
                W += p.p_up * (V_new - V)
                T, V = T_new, V_new
                label = "Constant pressure (expanding)"
        else:                                  # ---------------- cooling
            if V <= p.v_min * (1 + _TOL):      # on the lower stop
                T += q / (m * CV_AIR); q = 0.0
                label = "Constant volume (lower stop)"
            elif P > p.p_dn * (1 + _TOL):      # piston stuck: pressure falls
                T_ev = p.p_dn * V / (m * R_AIR)
                q_ev = m * CV_AIR * (T_ev - T)      # negative
                if q >= q_ev:
                    T += q / (m * CV_AIR); q = 0.0
                else:
                    T, q = T_ev, q - q_ev
                label = "Constant volume (piston held)"
            else:                              # piston falling at P_dn
                T_ev = p.p_dn * p.v_min / (m * R_AIR)
                q_ev = m * CP_AIR * (T_ev - T)      # negative
                if q >= q_ev:
                    T_new, q = T + q / (m * CP_AIR), 0.0
                else:
                    T_new, q = T_ev, q - q_ev
                V_new = m * R_AIR * T_new / p.p_dn
                W += p.p_dn * (V_new - V)
                T, V = T_new, V_new
                label = "Constant pressure (compressing)"
    return T, V, W, label


# ---- Spring-capable routines (used when k_spring > 0) -----------------------
def _root_larger(A2, A1, A0):
    """Physical root of A2 V^2 + A1 V + A0 = 0 (the one where the energy function increases
    with V), written in a form that stays accurate when A2 is tiny."""
    if abs(A2) < 1e-300:
        return -A0 / A1
    D = max(A1 * A1 - 4.0 * A2 * A0, 0.0)
    s = D ** 0.5
    if A1 >= 0.0:
        return -2.0 * A0 / (A1 + s)
    return (-A1 + s) / (2.0 * A2)


def _move_seg(p: PistonParams, m, T, V, q, up, adiabatic=False):
    """Move the piston through ONE region where the resisting pressure is
          P_b(V) = a + beta_r (V - V_s)      (beta_r = 0 below the spring, beta above it)
    adding heat q (kJ). The First Law with W = integral of P_b dV gives a quadratic in the
    final volume, solved exactly. If the region ends first (spring contact or a stop) the
    segment stops there and the unused heat is returned.
    adiabatic=True is the sudden-release case (q = 0, gas not yet at the resisting pressure).
    Returns (T, V, W, q_remaining, label)."""
    R_AIR, CV_AIR, CP_AIR = p.R, p.cv, p.cp      # properties of the chosen gas
    c = CV_AIR / R_AIR
    a = p.p_up if up else p.p_dn
    Vs, vmax, vmin = p.v_spring, p.v_max, p.v_min
    if up:
        spring_region = V >= Vs
        V_lim = vmax if spring_region else min(Vs, vmax)
        lab = "Spring-loaded (piston rising)" if spring_region else "Constant pressure (expanding)"
    else:
        spring_region = V > Vs
        V_lim = max(Vs, vmin) if spring_region else vmin
        lab = "Spring-loaded (piston falling)" if spring_region else "Constant pressure (compressing)"
    beta = p.beta if spring_region else 0.0
    Vref = Vs

    def Pb(v): return a + beta * (v - Vref) if beta else a
    def work(v2): return a * (v2 - V) + 0.5 * beta * ((v2 - Vref) ** 2 - (V - Vref) ** 2) if beta \
        else a * (v2 - V)

    mRT = m * R_AIR * T
    A2 = (c + 0.5) * beta
    A1 = (c + 1.0) * (a - beta * Vref)
    A0 = -c * mRT - a * V + (0.5 * beta * (Vref ** 2 - (V - Vref) ** 2) if beta else 0.0) - q
    V2 = _root_larger(A2, A1, A0)
    sgn = 1.0 if up else -1.0
    if (V2 - V_lim) * sgn <= 0.0:                       # the root is inside this region
        V2 = min(max(V2, min(V, V_lim)), max(V, V_lim))
        T2 = Pb(V2) * V2 / (m * R_AIR)
        return T2, V2, work(V2), 0.0, lab
    W = work(V_lim)                                      # region ends before the heat is used
    if adiabatic:
        return T - W / (m * CV_AIR), V_lim, W, 0.0, lab
    q_used = c * (Pb(V_lim) * V_lim - mRT) + W
    return Pb(V_lim) * V_lim / (m * R_AIR), V_lim, W, q - q_used, lab


def _release_spring(p: PistonParams, m, T, V):
    """Spring version of _release (adiabatic, irreversible move to the resisting pressure)."""
    R_AIR, CV_AIR, CP_AIR = p.R, p.cv, p.cp      # properties of the chosen gas
    W = 0.0
    for _ in range(4):
        P = m * R_AIR * T / V
        if P > p.p_up_at(V) * (1 + _TOL) and V < p.v_max * (1 - _TOL):
            T, V, w, _, _ = _move_seg(p, m, T, V, 0.0, True, adiabatic=True)
        elif P < p.p_dn_at(V) * (1 - _TOL) and V > p.v_min * (1 + _TOL):
            T, V, w, _, _ = _move_seg(p, m, T, V, 0.0, False, adiabatic=True)
        else:
            break
        W += w
    return T, V, W


def _advance_spring(p: PistonParams, m, T, V, q):
    """Spring version of _advance: add heat q, splitting at stops, spring contact and release."""
    R_AIR, CV_AIR, CP_AIR = p.R, p.cv, p.cp      # properties of the chosen gas
    W, label = 0.0, "idle"
    for _ in range(16):
        if abs(q) < 1e-15:
            break
        P = m * R_AIR * T / V
        if q > 0:
            Pu = p.p_up_at(V)
            if V >= p.v_max * (1 - _TOL):
                T += q / (m * CV_AIR); q = 0.0
                label = "Constant volume (upper stop)"
            elif P < Pu * (1 - _TOL):
                T_ev = Pu * V / (m * R_AIR)
                q_ev = m * CV_AIR * (T_ev - T)
                if q <= q_ev:
                    T += q / (m * CV_AIR); q = 0.0
                else:
                    T, q = T_ev, q - q_ev
                label = "Constant volume (piston held)"
            else:
                T, V, w, q, label = _move_seg(p, m, T, V, q, True)
                W += w
        else:
            Pd = p.p_dn_at(V)
            if V <= p.v_min * (1 + _TOL):
                T += q / (m * CV_AIR); q = 0.0
                label = "Constant volume (lower stop)"
            elif P > Pd * (1 + _TOL):
                T_ev = Pd * V / (m * R_AIR)
                q_ev = m * CV_AIR * (T_ev - T)
                if q >= q_ev:
                    T += q / (m * CV_AIR); q = 0.0
                else:
                    T, q = T_ev, q - q_ev
                label = "Constant volume (piston held)"
            else:
                T, V, w, q, label = _move_seg(p, m, T, V, q, False)
                W += w
    return T, V, W, label


def simulate(p: PistonParams, dt: float = 0.05) -> Result:
    """Run the heat schedule and return the full time history.
    dt only sets how often results are SAMPLED; for the ideal device (no heat loss, no leak) the
    physics is exact per step. Real-device effects, when switched on, are applied per sample step:
      * heat loss  Q_loss = UA (T - T_amb) dt   (UA = UA_MAX (1 - insulation)); a predictor-corrector
        (Heun) step is used, so the error shrinks as dt^2;
      * leakage    dm = m * leak * (P - P_atm)/100 kPa * dt  whenever P > P_atm. The leaked gas leaves at
        the cylinder temperature and carries its internal energy cv T dm with it; the energy balance
        is  Q - W - E_leak = dU  and still closes to round-off;
      * safety limits end the run at the first sample that exceeds the pressure or temperature limit."""
    errors, _ = check_params(p)
    if errors:
        raise ValueError(" ".join(errors))

    R, CV, CP = p.R, p.cv, p.cp
    m = p.mass
    T, V = p.t0, p.v0
    spring = p.k_spring > 0.0
    advance = _advance_spring if spring else _advance
    release = _release_spring if spring else _release
    T, V, W0 = release(p, m, T, V)             # initial release
    U0 = m * CV * p.t0                         # reference: the user's stated state
    t_list = [0.0]
    P_list = [m * R * T / V]
    T_list, V_list, m_list = [T], [V], [m]
    Q_c, W_c, F_c = [0.0], [W0], [0.0]
    Qh_c, Ql_c, El_c = [0.0], [0.0], [0.0]
    qdot_list, labels = [0.0], ["Initial state" if W0 == 0 else "Piston released"]

    UA, leaky = p.ua, p.leak > 0.0
    t = 0.0
    q_cum, w_cum, f_cum, qh_cum, ql_cum, el_cum = 0.0, W0, 0.0, 0.0, 0.0, 0.0
    notes, events, stop, failed = [], [], False, False
    for power, duration in p.schedule:
        if stop:
            break
        n = max(1, int(round(duration / dt)))
        h = duration / n
        for _ in range(n):
            V_old = V
            W = 0.0
            if leaky:                          # gas escapes through the seal while P > P_atm
                P_now = m * R * T / V
                frac = min(LEAK_MAX_FRAC, p.leak * max(0.0, P_now - p.p_atm) / 100.0 * h)
                dm = m * frac
                el_cum += CV * T * dm
                m -= dm
                T, V, w_rel = release(p, m, T, V)      # the piston settles on the lower pressure
                W += w_rel
            if UA > 0.0:                       # Heun step for the heat loss
                q_loss = UA * (T - p.t_amb) * h
                T1, _, _, _ = advance(p, m, T, V, power * h - q_loss)
                q_loss = UA * (0.5 * (T + T1) - p.t_amb) * h
            else:
                q_loss = 0.0
            T, V, w_adv, lab = advance(p, m, T, V, power * h - q_loss)
            W += w_adv
            if T < T_FLOOR:                    # physically invalid: discard step, stop
                notes.append(
                    f"Run stopped at t = {t:.2f} s: the gas would drop below "
                    f"{T_FLOOR:.0f} K. Reduce the cooling power or duration.")
                stop = True
                break
            q_cum += power * h - q_loss
            qh_cum += power * h
            ql_cum += q_loss
            w_cum += W
            f_cum += p.f_friction * abs(V - V_old) / p.area / 1000.0  # kJ
            t += h
            P_new = m * R * T / V
            t_list.append(t); T_list.append(T); V_list.append(V); m_list.append(m)
            P_list.append(P_new)
            Q_c.append(q_cum); W_c.append(w_cum); F_c.append(f_cum)
            Qh_c.append(qh_cum); Ql_c.append(ql_cum); El_c.append(el_cum)
            qdot_list.append(power); labels.append(lab)
            if p.p_safe > 0 and P_new > p.p_safe:       # consequence: over-pressure
                events.append((t, "pressure",
                               f"SAFETY LIMIT EXCEEDED at t = {t:.2f} s: pressure {P_new:.0f} kPa is above "
                               f"the cylinder limit of {p.p_safe:.0f} kPa. The relief valve opens and the run is aborted."))
                failed = stop = True
                break
            if p.t_safe > 0 and T > p.t_safe:           # consequence: overheating
                events.append((t, "temperature",
                               f"OVERHEATING at t = {t:.2f} s: gas temperature {T:.0f} K is above the limit of "
                               f"{p.t_safe:.0f} K. The seals fail and the run is aborted."))
                failed = stop = True
                break

    T_a, V_a, m_a = np.array(T_list), np.array(V_list), np.array(m_list)
    U_a = m_a * CV * T_a
    return Result(
        params=p, mass=m_list[0], t=np.array(t_list), P=np.array(P_list), T=T_a, V=V_a,
        x=V_a / p.area, U=U_a, Q=np.array(Q_c), W=np.array(W_c),
        Qdot=np.array(qdot_list), regime=labels, E_fric=np.array(F_c),
        release_work=W0, U_init=U0, notes=notes,
        m_hist=m_a, Q_heater=np.array(Qh_c), Q_loss=np.array(Ql_c), E_leak=np.array(El_c),
        events=events, failed=failed)


def with_schedule(p: PistonParams, schedule) -> PistonParams:
    """Convenience: copy of p with a different heat schedule."""
    return replace(p, schedule=list(schedule))
