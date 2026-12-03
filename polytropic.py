"""
polytropic.py -- Polytropic processes  P V^n = constant  for the air in the cylinder.

Physics only (no Streamlit, no drawing). The gas follows a user-chosen path with exponent n
while some outside agent (a controlled load / external mechanism) moves the piston; the First
Law then DEFINES the heat that must flow:

    W = integral of P dV = (P2 V2 - P1 V1) / (1 - n)      (n != 1)
    W = P1 V1 ln(V2 / V1)                                  (n = 1, isothermal)
    dU = m cv (T2 - T1)          Q = dU + W
    Q = m c_n (T2 - T1)          with the polytropic specific heat  c_n = cv (n - gamma)/(n - 1)

Special cases that the app shows side by side:
    n = 0      isobaric (constant pressure)          n = 1      isothermal (T = const)
    n = gamma  isentropic (adiabatic, Q = 0)         n -> inf   isochoric (constant volume)

The result is returned as a thermo.Result so the same animated dashboard can display it.
"""
from dataclasses import dataclass
import numpy as np
from thermo import (PistonParams, Result, R_AIR, CV_AIR, CP_AIR, GAMMA, T_FLOOR, T_CP_LIMIT)

N_ISOCHORIC = float("inf")


@dataclass
class PolyParams:
    p1: float = 400.0         # kPa  initial pressure
    t1: float = 400.0         # K    initial temperature
    v1: float = 0.010         # m^3  initial volume
    n: float = 1.3            # polytropic exponent (use inf for isochoric)
    ratio: float = 3.0        # V2/V1 (isochoric: P2/P1)
    area: float = 0.05        # m^2  piston area (only sets the picture)
    duration: float = 8.0     # s    time the process takes (only sets the animation speed)
    x_max: float = 0.0        # m    upper stop (0 = chosen automatically)

    @property
    def isochoric(self): return not np.isfinite(self.n)
    @property
    def mass(self): return self.p1 * self.v1 / (R_AIR * self.t1)
    @property
    def v2(self): return self.v1 if self.isochoric else self.v1 * self.ratio


def check_poly(pp: PolyParams):
    errs = []
    if pp.p1 <= 0 or pp.t1 <= 0 or pp.v1 <= 0:
        errs.append("Initial pressure, temperature and volume must be positive.")
    if pp.ratio <= 0:
        errs.append("The ratio must be positive.")
    if not pp.isochoric and not (-2.0 <= pp.n <= 6.0):
        errs.append("Choose n between -2 and 6 (or use the isochoric option).")
    return errs


def state_at(pp: PolyParams, f):
    """State when the process is a fraction f in [0, 1] complete (f scales V, or P if isochoric).
    Returns (P, V, T)."""
    m = pp.mass
    if pp.isochoric:
        V = pp.v1
        P = pp.p1 * (1.0 + (pp.ratio - 1.0) * f)
    else:
        V = pp.v1 * (1.0 + (pp.ratio - 1.0) * f)
        P = pp.p1 * (pp.v1 / V) ** pp.n
    return P, V, P * V / (m * R_AIR)


def work_to(pp: PolyParams, P, V):
    """Boundary work done by the gas from the start to (P, V) [kJ]."""
    if pp.isochoric:
        return 0.0 * P
    if abs(pp.n - 1.0) < 1e-9:
        return pp.p1 * pp.v1 * np.log(V / pp.v1)
    return (P * V - pp.p1 * pp.v1) / (1.0 - pp.n)


def poly_specific_heat(n):
    """c_n = cv (n - gamma)/(n - 1)  [kJ/kg K]; infinite for n = 1, cv for n -> inf."""
    if not np.isfinite(n):
        return CV_AIR
    if abs(n - 1.0) < 1e-9:
        return float("inf")
    return CV_AIR * (n - GAMMA) / (n - 1.0)


def end_state(pp: PolyParams):
    """Closed-form end state and energy terms (used for the summary table and validation)."""
    m = pp.mass
    P2, V2, T2 = state_at(pp, 1.0)
    W = float(work_to(pp, P2, V2))
    dU = m * CV_AIR * (T2 - pp.t1)
    Q = dU + W
    return dict(P2=P2, V2=V2, T2=T2, W=W, dU=dU, Q=Q, c_n=poly_specific_heat(pp.n),
                m=m, expansion=bool(V2 > pp.v1 * (1 + 1e-12)),
                heat=("added" if Q > 1e-9 else "removed" if Q < -1e-9 else "none (adiabatic)"))


def simulate_poly(pp: PolyParams, samples=241) -> Result:
    """Sample the polytropic path in time (smooth ease-in/out) and return a thermo.Result."""
    errs = check_poly(pp)
    if errs:
        raise ValueError(" ".join(errs))
    m = pp.mass
    tau = np.linspace(0.0, 1.0, samples)
    f = tau * tau * (3.0 - 2.0 * tau)                       # smoothstep: eases in and out
    P = np.empty(samples); V = np.empty(samples); T = np.empty(samples)
    for i, fi in enumerate(f):
        P[i], V[i], T[i] = state_at(pp, fi)
    W = np.array([float(work_to(pp, P[i], V[i])) for i in range(samples)])
    U = m * CV_AIR * T
    U0 = m * CV_AIR * pp.t1
    Q = (U - U0) + W                                        # First Law defines the heat
    t = tau * pp.duration
    qdot = np.gradient(Q, t)
    x = V / pp.area
    x_hi = max(x.max(), pp.x_max) if pp.x_max else x.max() * 1.15
    x_lo = x.min() * 0.85
    params = PistonParams(p0=pp.p1, t0=pp.t1, v0=pp.v1, area=pp.area, x_min=x_lo, x_max=x_hi,
                          m_piston=0.0, f_applied=0.0, schedule=[(0.0, pp.duration)])
    direction = ("pressure rising" if pp.ratio > 1 else "pressure falling") if pp.isochoric \
        else ("expanding" if pp.ratio > 1 else "compressing")
    nlab = "isochoric" if pp.isochoric else f"n = {pp.n:.2f}"
    labels = ["Initial state"] + [f"Polytropic ({nlab}): {direction}"] * (samples - 1)
    notes = []
    if T.max() > T_CP_LIMIT:
        notes.append(f"Peak temperature {T.max():.0f} K exceeds {T_CP_LIMIT:.0f} K: the constant "
                     "specific-heat assumption becomes inaccurate.")
    if T.min() < T_FLOOR:
        notes.append(f"The gas would drop below {T_FLOOR:.0f} K: the ideal-gas model is invalid.")
    return Result(params=params, mass=m, t=t, P=P, T=T, V=V, x=x, U=U, Q=Q, W=W, Qdot=qdot,
                  regime=labels, E_fric=np.zeros(samples), release_work=0.0, U_init=U0,
                  notes=notes, kind="poly", n_poly=pp.n)


# ---- Comparison of several processes from the SAME initial state --------------------------
STANDARD = (("Isobaric", 0.0), ("Isothermal", 1.0), ("Isentropic", GAMMA))


def process_family(pp: PolyParams, n_values=None, points=200):
    """Curves P(V), T(V) and energy terms for several n, all starting at the same state and
    going to the same final volume V2 = ratio * V1 (isochoric shown as a vertical line)."""
    if pp.isochoric:
        pp = PolyParams(**{**pp.__dict__, "n": 1.3, "ratio": 3.0})
    m = pp.mass
    ns = [(f"{nm} (n = {nv:g})", nv) for nm, nv in STANDARD]
    ns.append((f"Your process (n = {pp.n:g})", pp.n))
    out = []
    for name, nv in ns:
        q = PolyParams(**{**pp.__dict__, "n": nv})
        Vs = np.linspace(pp.v1, pp.v2, points)
        Ps = pp.p1 * (pp.v1 / Vs) ** nv
        info = end_state(q)
        out.append(dict(name=name, n=nv, V=Vs, P=Ps, T=Ps * Vs / (m * R_AIR), **info))
    # isochoric: straight down/up to the pressure of the user's process at V2
    P_end = out[-1]["P2"]
    Ps = np.linspace(pp.p1, P_end, points)
    Q_iso = m * CV_AIR * (P_end * pp.v1 / (m * R_AIR) - pp.t1)
    out.append(dict(name="Isochoric (n = inf)", n=N_ISOCHORIC, V=np.full(points, pp.v1), P=Ps,
                    T=Ps * pp.v1 / (m * R_AIR), P2=P_end, V2=pp.v1,
                    T2=P_end * pp.v1 / (m * R_AIR), W=0.0, dU=Q_iso, Q=Q_iso,
                    c_n=CV_AIR, m=m, expansion=False,
                    heat="added" if Q_iso > 0 else "removed"))
    return out
