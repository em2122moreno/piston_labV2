"""
visuals.py -- Drawing code (Matplotlib). No physics here: it only DISPLAYS a Result
produced by thermo.simulate(). Kept separate from app.py so the figures can be
tested without Streamlit.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib import colors

from thermo import CV_AIR

BLUE, RED, GREEN, GREY, INK = "#2563eb", "#dc2626", "#16a34a", "#6b7280", "#111827"
CASE_COLORS = {"A": "#2563eb", "B": "#ea580c"}
T_NORM = colors.Normalize(vmin=250, vmax=1000)
GAS_CMAP = matplotlib.colormaps["coolwarm"]


def _style(ax, xlabel, ylabel, title=None):
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    if title:
        ax.set_title(title, fontsize=9, loc="left", fontweight="bold")
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.25, lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def draw_piston(ax, res, i):
    """Animated-piston view of frame i: gas colour = temperature."""
    p = res.params
    x, T = res.x[i], res.T[i]
    xmax = p.x_max
    L, Rr = 0.20, 0.80                       # cylinder wall positions
    th = 0.05 * xmax                         # piston thickness
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.30 * xmax, 1.38 * xmax)
    ax.axis("off")
    # gas
    ax.add_patch(Rectangle((L, 0), Rr - L, x, color=GAS_CMAP(T_NORM(T)), alpha=0.85, lw=0))
    # walls + base
    ax.plot([L, L, Rr, Rr], [xmax * 1.02, 0, 0, xmax * 1.02], color=INK, lw=3, solid_capstyle="round")
    # mechanical stops
    for xs, name in ((p.x_min, "lower stop"), (p.x_max, "upper stop")):
        ax.plot([L, L + 0.07], [xs, xs], color=GREY, lw=3)
        ax.plot([Rr - 0.07, Rr], [xs, xs], color=GREY, lw=3)
        ax.text(Rr + 0.02, xs, name, fontsize=6.5, va="center", color=GREY)
    # piston
    ax.add_patch(Rectangle((L + 0.005, x), Rr - L - 0.01, th, color="#374151", zorder=3))
    # applied weights: one block per 2500 N (max 8)
    n_w = int(min(8, round(p.f_applied / 2500.0)))
    for k in range(n_w):
        ax.add_patch(Rectangle((0.32, x + th + k * 0.055 * xmax), 0.36, 0.05 * xmax,
                               color="#9ca3af", ec=INK, lw=0.6, zorder=3))
    ax.text(0.5, x + th + max(n_w, 1) * 0.055 * xmax + 0.02 * xmax,
            f"load {p.f_applied:,.0f} N", ha="center", fontsize=7, color=INK)
    # heat arrows under the cylinder
    q = res.Qdot[i]
    if abs(q) > 1e-9:
        col = RED if q > 0 else BLUE
        for xa in (0.35, 0.5, 0.65):
            a, b = (-0.08 * xmax, -0.01 * xmax) if q > 0 else (-0.01 * xmax, -0.08 * xmax)
            ax.add_patch(FancyArrowPatch((xa, a), (xa, b), arrowstyle="-|>", mutation_scale=10,
                                         color=col, lw=2))
        ax.text(0.5, -0.17 * xmax, f"{'heating' if q > 0 else 'cooling'} {abs(q):.1f} kW",
                ha="center", fontsize=8, color=col, fontweight="bold")
    # readout
    ax.text(0.02, 1.34 * xmax,
            f"P {res.P[i]:6.1f} kPa\nT {T:6.1f} K\nV {res.V[i]:.4f} m$^3$",
            fontsize=8, va="top", family="monospace", color=INK)


def dashboard(res, i):
    """Piston + live plots up to frame i + energy-balance bars."""
    fig = plt.figure(figsize=(11.5, 5.8), dpi=80)
    gs = fig.add_gridspec(2, 4, width_ratios=[1.05, 1, 1, 0.8], wspace=0.5, hspace=0.55,
                          left=0.02, right=0.99, top=0.93, bottom=0.10)
    axp = fig.add_subplot(gs[:, 0])
    draw_piston(axp, res, i)

    t = res.t
    def trace(ax, y, color, ylabel, title):
        ax.plot(t, y, color=color, alpha=0.2, lw=1.2)                # full run, faint
        ax.plot(t[: i + 1], y[: i + 1], color=color, lw=2)           # history
        ax.plot(t[i], y[i], "o", color=color, ms=6)                  # now
        _style(ax, "time [s]", ylabel, title)
        ax.set_xlim(0, max(t[-1], 1e-9))

    trace(fig.add_subplot(gs[0, 1]), res.P, BLUE, "P [kPa]", "Pressure")
    trace(fig.add_subplot(gs[0, 2]), res.T, RED, "T [K]", "Temperature")
    trace(fig.add_subplot(gs[1, 1]), res.V, GREEN, "V [m$^3$]", "Volume")

    axpv = fig.add_subplot(gs[1, 2])
    axpv.plot(res.V, res.P, color=GREY, alpha=0.25, lw=1.2)
    axpv.plot(res.V[: i + 1], res.P[: i + 1], color=INK, lw=2)
    axpv.plot(res.V[i], res.P[i], "o", color=INK, ms=6)
    for v in (res.params.v_min, res.params.v_max):
        axpv.axvline(v, color=GREY, ls="--", lw=0.8)
    _style(axpv, "V [m$^3$]", "P [kPa]", "P-V diagram")

    axe = fig.add_subplot(gs[:, 3])
    dU = res.U[i] - res.U_init
    vals = [res.Q[i], res.W[i], dU]
    axe.bar(["Q in", "W out", "$\\Delta$U"], vals, color=[RED, GREEN, BLUE], width=0.6)
    axe.axhline(0, color=INK, lw=0.8)
    err = dU - (res.Q[i] - res.W[i])
    _style(axe, "", "energy [kJ]",
           f"Energy balance\nQ - W - $\\Delta$U = {-err:.0e} kJ")
    return fig


def compare_figure(resA, resB):
    """Overlay of two cases on P-V, T(t), V(t), P(t)."""
    fig, axs = plt.subplots(2, 2, figsize=(10, 6.2), dpi=80)
    fig.subplots_adjust(hspace=0.45, wspace=0.28, left=0.08, right=0.98, top=0.92, bottom=0.09)
    for tag, r in (("A", resA), ("B", resB)):
        c = CASE_COLORS[tag]
        axs[0, 0].plot(r.t, r.P, color=c, lw=2, label=f"Case {tag}")
        axs[0, 1].plot(r.t, r.T, color=c, lw=2, label=f"Case {tag}")
        axs[1, 0].plot(r.t, r.V, color=c, lw=2, label=f"Case {tag}")
        axs[1, 1].plot(r.V, r.P, color=c, lw=2, label=f"Case {tag}")
    _style(axs[0, 0], "time [s]", "P [kPa]", "Pressure")
    _style(axs[0, 1], "time [s]", "T [K]", "Temperature")
    _style(axs[1, 0], "time [s]", "V [m$^3$]", "Volume")
    _style(axs[1, 1], "V [m$^3$]", "P [kPa]", "P-V diagram")
    axs[0, 0].legend(fontsize=8, frameon=False)
    return fig


def sweep_figure(x, ys, xlabel, ylabels, title=None):
    """Simple parameter-sweep plot for the report investigations."""
    n = len(ys)
    fig, axs = plt.subplots(1, n, figsize=(4.2 * n, 3.4), dpi=90)
    axs = np.atleast_1d(axs)
    for ax, y, yl in zip(axs, ys, ylabels):
        ax.plot(x, y, "o-", color=BLUE, lw=2, ms=4)
        _style(ax, xlabel, yl)
    if title:
        fig.suptitle(title, fontsize=10, fontweight="bold")
    fig.tight_layout()
    return fig
