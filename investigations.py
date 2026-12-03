"""
investigations.py -- Generates the five investigations required by the project handout.

Run:  python investigations.py
Output: investigations/inv1_*.png ... inv5_*.png  and  investigations/summary.csv
Use these figures and tables directly in the report (Simulation Results section).
"""
import os, csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from dataclasses import replace
from thermo import PistonParams, simulate, R_AIR, CP_AIR, CV_AIR
import visuals

OUT = "investigations"
os.makedirs(OUT, exist_ok=True)
rows = []   # for summary.csv


def log(inv, **kw):
    rows.append({"investigation": inv, **kw})


# Base system: 0.0116 kg of air resting on the lower stop at 100 kPa, 300 K.
BASE = PistonParams(p0=100.0, t0=300.0, v0=0.01, area=0.05, x_min=0.20, x_max=1.00,
                    m_piston=20.0, f_applied=0.0, f_friction=0.0, schedule=[(3.0, 1.0)])

# ---------------------------------------------------------------------------
# 1. Effect of the load on the final state (fixed heat Q = 3 kJ)
# ---------------------------------------------------------------------------
loads = np.arange(0, 20001, 1000)
T_f, V_f, W, P_f = [], [], [], []
for F in loads:
    r = simulate(replace(BASE, f_applied=float(F)))
    T_f.append(r.T[-1]); V_f.append(r.V[-1]); W.append(r.W[-1]); P_f.append(r.P[-1])
    log(1, load_N=F, P_final_kPa=r.P[-1], T_final_K=r.T[-1], V_final_m3=r.V[-1],
        Q_kJ=r.Q[-1], W_kJ=r.W[-1], dU_kJ=r.U[-1] - r.U_init)
fig = visuals.sweep_figure(loads, [P_f, T_f, V_f, W], "load on piston [N]",
                           ["final P [kPa]", "final T [K]", "final V [m$^3$]", "boundary work W [kJ]"],
                           "Investigation 1: same 3 kJ of heat, different loads")
fig.savefig(f"{OUT}/inv1_load_sweep.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 2. Heating rate at fixed total heat (Q = 3 kJ): does the rate change the end state?
# ---------------------------------------------------------------------------
durations = np.array([0.5, 1, 2, 3, 5, 10, 20])
Tf2, Vf2 = [], []
for d in durations:
    r = simulate(replace(BASE, f_applied=2000.0, schedule=[(3.0 / d, float(d))]))
    Tf2.append(r.T[-1]); Vf2.append(r.V[-1])
    log(2, duration_s=d, power_kW=3.0 / d, T_final_K=r.T[-1], V_final_m3=r.V[-1], W_kJ=r.W[-1])
spread = max(Tf2) - min(Tf2)
fig = visuals.sweep_figure(durations, [Tf2, Vf2], "heating time [s] (Q fixed at 3 kJ)",
                           ["final T [K]", "final V [m$^3$]"],
                           f"Investigation 2: end state depends on Q, not on rate (spread {spread:.1e} K)")
fig.savefig(f"{OUT}/inv2_heating_rate.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 3. Friction: heat then cool, P-V hysteresis loops
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6.2, 4.4), dpi=90)
for Ff, c in zip((0, 500, 1500, 3000), ("#2563eb", "#16a34a", "#ea580c", "#dc2626")):
    p = replace(BASE, p0=105.0, v0=0.02, f_applied=0.0, f_friction=float(Ff),
                schedule=[(2.0, 4.0), (-2.0, 4.0)])
    p = replace(p, p0=p.p_eq)
    r = simulate(p, dt=0.02)
    ax.plot(r.V, r.P, color=c, lw=2, label=f"friction {Ff} N")
    log(3, friction_N=Ff, Q_kJ=r.Q[-1], W_kJ=r.W[-1], dU_kJ=r.U[-1] - r.U_init,
        friction_heat_kJ=r.E_fric[-1], max_energy_err_kJ=abs(r.energy_error).max())
ax.set_xlabel("V [m$^3$]"); ax.set_ylabel("P [kPa]")
ax.set_title("Investigation 3: friction opens the P-V loop", fontsize=10, fontweight="bold")
ax.grid(alpha=.25); ax.legend(fontsize=8, frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/inv3_friction_loops.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 4. Position of the upper stop: where does the extra heat go?
# ---------------------------------------------------------------------------
xmaxs = np.arange(0.25, 1.01, 0.05)
W4, P4, T4 = [], [], []
for xm in xmaxs:
    p = replace(BASE, x_max=float(xm), p0=100.0, f_applied=0.0, schedule=[(5.0, 2.0)])   # Q = 10 kJ
    r = simulate(p)
    W4.append(r.W[-1]); P4.append(r.P[-1]); T4.append(r.T[-1])
    log(4, x_max_m=xm, W_kJ=r.W[-1], P_final_kPa=r.P[-1], T_final_K=r.T[-1], V_final_m3=r.V[-1])
fig = visuals.sweep_figure(xmaxs, [W4, P4, T4], "upper stop height [m]",
                           ["boundary work W [kJ]", "final P [kPa]", "final T [K]"],
                           "Investigation 4: 10 kJ of heat, different stop positions")
fig.savefig(f"{OUT}/inv4_stop_position.png"); plt.close(fig)

# ---------------------------------------------------------------------------
# 5. Out-of-equilibrium start: sudden release (adiabatic, irreversible)
# ---------------------------------------------------------------------------
p0s = np.arange(60, 601, 30)
T5, V5, W5 = [], [], []
for p0 in p0s:
    p = PistonParams(p0=float(p0), t0=300.0, v0=0.02, area=0.05, x_min=0.05, x_max=1.5,
                     m_piston=20.0, f_applied=0.0, schedule=[(0.0, 1.0)])
    r = simulate(p)
    T5.append(r.T[-1]); V5.append(r.V[-1]); W5.append(r.release_work)
    log(5, p0_kPa=p0, P_eq_kPa=p.p_eq, T_final_K=r.T[-1], V_final_m3=r.V[-1],
        release_work_kJ=r.release_work, energy_err_kJ=abs(r.energy_error).max())
fig = visuals.sweep_figure(p0s, [T5, V5, W5], "initial pressure [kPa]  (load pressure = 105 kPa)",
                           ["final T [K]", "final V [m$^3$]", "release work [kJ]"],
                           "Investigation 5: releasing the piston from a non-equilibrium state")
fig.savefig(f"{OUT}/inv5_release.png"); plt.close(fig)

# ---------------------------------------------------------------------------
keys = sorted({k for r in rows for k in r})
with open(f"{OUT}/summary.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

print("Investigation 1: load 0 -> 20 kN: final T %.0f -> %.0f K, W %.2f -> %.2f kJ" % (T_f[0], T_f[-1], W[0], W[-1]))
print("Investigation 2: spread in final T over a 40x change of heating rate = %.2e K" % spread)
fr = [(r["friction_N"], float(r["friction_heat_kJ"])) for r in rows if r["investigation"] == 3]
print("Investigation 3: friction heat dissipated (N -> kJ): " +
      ", ".join(f"{float(a):.0f}->{b:.2f}" for a, b in fr) +
      "  (not monotonic: very high friction keeps the piston stuck, so it slides less)")
print("Investigation 4: W saturates at %.2f kJ once the stop is out of reach" % max(W4))
print("Investigation 5: T drops when released from high pressure, rises when compressed")
print("Figures + summary.csv written to ./%s/" % OUT)
