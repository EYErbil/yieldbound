"""All figures and generated tables of the paper, in its style (src/paper_style.py).

python -m src.paper_figures      (= python run.py paper; needs the results of all other steps)
Writes paper/figures/fig_<name>.{pdf,png} and fig_<name>_data.csv (the plotted numbers), paper/tables/table*.tex and
paper/figures/numbers.json (figure-derived numbers quoted in the text). Figures: problem (data and model), bounds
(identifiability), points_noise (measurement points and noise), accuracy (error distributions, simulation budget,
training range), experiments (measured profiles and distance from exact Bayes), flowcurves (measured flow curves and
slip), detection (failure detectors), duct (square duct), pooling (several pressure gradients), calibration, and
overview (the measurement, and three laws that one profile cannot tell apart). Every plotted quantity is read from a result file named in the
function; the only quantities computed here are analytical (exact solution, Cramer-Rao bound) or simple aggregates
(medians, root-mean-squares per bin) of logged per-profile errors.
"""
import json

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator, PercentFormatter

from src import paper_style as ps
from src import physics as ph
from src.config import ROOT
from src.identifiability import crlb
from src.metrics import flow_curve_log_rms
from src.models import v_noslip, v_slip

OUT = ROOT / "paper" / "figures"
EXP = ROOT / "data" / "experimental"
C = ps.OKABE_ITO
NUM = {}  # numbers quoted in the paper text


def _logy(ax, lo, hi, ticks=(0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0), axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    (ax.set_yscale if axis == "y" else ax.set_xscale)("log")
    (ax.set_ylim if axis == "y" else ax.set_xlim)(lo, hi)
    a.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    a.set_major_formatter(FuncFormatter(ps.pct))
    a.set_minor_locator(FixedLocator([d * k for d in (1e-4, 1e-3, 1e-2, 1e-1, 1, 10) for k in range(2, 10)]))
    a.set_minor_formatter(NullFormatter())


def _boot(v, n=2000, seed=20261122):
    """95 % bootstrap interval of the median of v."""
    v = np.asarray(v, float)
    r = np.random.default_rng(seed)
    med = np.median(v[r.integers(0, len(v), (n, len(v)))], axis=1)
    return float(np.percentile(med, 2.5)), float(np.percentile(med, 97.5))


def _rms(s):
    return float(np.sqrt(np.mean(np.square(s))))


# ----------------------------------------------------------------------------------------------------------------
def _equivalent_laws(beta0=0.5, n0=0.55, m=8, noise=0.01):
    """The reference law and the two laws with the lowest and the highest yield stress whose velocities stay within
    the noise at all m points. For a fixed plug radius beta = tau_y / tau_w the other two parameters are fitted by
    least squares to the noise-free reference velocities; beta is moved until the largest difference equals
    noise x centreline velocity. Returns the radii, the centreline velocity and theta = (beta, n, kappa) of the
    three laws (lowest yield stress, reference, highest)."""
    from scipy.optimize import brentq, least_squares
    x = np.arange(m) / (m - 1)
    th0 = np.array([beta0, n0, 0.0])
    u0 = v_noslip(x, th0[None])[0][0]
    uc = v_noslip(np.zeros(1), th0[None])[0][0, 0]

    def refit(beta):
        f = least_squares(lambda q: (v_noslip(x, np.array([[beta, q[0], q[1]]]))[0][0] - u0) / uc, [n0, 0.0],
                          bounds=([0.05, -10.0], [3.0, 10.0]), xtol=1e-14, ftol=1e-14, gtol=1e-14)
        return np.array([beta, f.x[0], f.x[1]]), float(np.abs(f.fun).max())

    lo = brentq(lambda v: refit(v)[1] - noise, 0.2 * beta0, beta0 * (1 - 1e-3), xtol=1e-10)
    hi = brentq(lambda v: refit(v)[1] - noise, beta0 * (1 + 1e-3), min(0.95, 1.6 * beta0), xtol=1e-10)
    return x, uc, [refit(lo)[0], th0, refit(hi)[0]]


def fig_overview():
    """The measurement and what it leaves open. (a) Pipe, plug, stress and velocity distributions, measured points and
    pressure taps (schematic). (b) Three Herschel-Bulkley laws whose velocities agree within the noise at eight
    points. (c) Their flow curves."""
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, Rectangle
    ink, g, ochre = C["black"], "0.25", "#B0892A"
    fig = plt.figure(figsize=(ps.TEXT_W, 2.7))

    # ---- a: the set-up
    ax = fig.add_axes([0.0, 0.0, 0.435, 0.86])
    ax.set_xlim(0, 12)
    ax.set_ylim(-1.62, 1.76)
    ax.axis("off")
    beta, phi, x0, x1 = 0.42, 0.22, 0.35, 11.65
    ax.add_patch(Rectangle((x0, -beta), x1 - x0, 2 * beta, fc="0.91", ec="none", zorder=0))
    for s in (1, -1):
        ax.plot([x0, x1], [s * beta, s * beta], color="0.5", lw=0.6, ls=(0, (4, 3)), zorder=1)
        ax.plot([x0, x1], [s, s], color="0.2", lw=2.0, solid_capstyle="butt", zorder=4)
        for xh in np.arange(x0 + 0.1, x1 - 0.05, 0.3):
            ax.plot([xh, xh + 0.17], [s * 1.02, s * 1.14], color="0.4", lw=0.5, zorder=1)
    ax.plot([0.05, 11.95], [0, 0], color="0.45", lw=0.6, ls=(0, (9, 3, 2, 3)), zorder=1)

    def arr(p, q, style="-|>", lw=0.7, col=g, ms=6):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=ms, lw=lw, color=col, shrinkA=0, shrinkB=0,
                                     zorder=5, clip_on=False))

    xs, ws = 1.3, 1.1  # shear stress, linear in r
    ax.plot([xs, xs], [-1, 1], color=g, lw=0.7, zorder=3)
    ax.plot([xs + ws, xs, xs + ws], [-1, 0, 1], color=ink, lw=1.2, zorder=3)
    for yy in (-0.78, 0.78):
        arr((xs, yy), (xs + ws * abs(yy) - 0.03, yy), col="0.45", lw=0.5, ms=5)
    ax.plot([xs + ws * beta] * 2, [beta, -beta], "o", ms=2.8, color=ink, zorder=6)
    ax.text(xs + ws * beta + 0.14, beta + 0.03, r"$\tau_y$", fontsize=8, color=ink, va="bottom", ha="left")
    ax.text(xs + ws + 0.1, 0.93, r"$\tau_w$", fontsize=8, color=ink, va="top", ha="left")
    ax.text(xs - 0.1, -1.27, r"shear stress $\tau = \tau_w\, r/R$", fontsize=7.4, color=ink, ha="left", va="top")
    xv, wv = 6.4, 3.2  # velocity, with wall slip
    r = np.linspace(0, 1, 300)
    u = v_slip(r, np.array([[beta, 0.5, 0.0, phi]]))[0][0]
    u = u / u[0]
    ax.plot([xv, xv], [-1, 1], color=g, lw=0.7, zorder=3)
    for s in (1, -1):
        ax.plot(xv + wv * u, s * r, color=ink, lw=1.5, zorder=5)
    for yy in np.linspace(-0.86, 0.86, 9):
        arr((xv, yy), (xv + wv * float(np.interp(abs(yy), r, u)) - 0.04, yy), col="0.55", lw=0.5, ms=5)
    xm = np.arange(8) / 7
    um = np.interp(xm, r, u)
    ax.plot(xv + wv * um, xm, "o", ms=4.2, mfc="white", mec=C["blue"], mew=1.2, zorder=7)
    ax.annotate(r"$m$ velocities $u(r_i)$", xy=(xv + wv * um[6] + 0.1, xm[6] + 0.04), xytext=(9.95, 1.3), fontsize=7.4,
                color=C["blue"], ha="center", va="bottom",
                arrowprops=dict(arrowstyle="-", lw=0.6, color=C["blue"], shrinkA=1, shrinkB=2))
    arr((xv, -1.17), (xv + wv * float(u[-1]), -1.17), style="<|-|>", lw=0.6, ms=4.5)
    ax.text(xv + wv * float(u[-1]) + 0.12, -1.17, r"wall slip $u_s$", fontsize=7.4, color=g, va="center", ha="left")
    ax.text(xv + 0.45 * wv, -0.62, r"$u(r)$", fontsize=8, color=ink, ha="center", va="center",
            bbox=dict(fc="white", ec="none", pad=0.5))
    ax.text(4.2, 0.19, "unyielded plug", fontsize=7.6, color=g, ha="center", va="center")
    ax.text(4.2, 0.72, "sheared layer", fontsize=7.6, color=g, ha="center", va="center")
    arr((3.35, -0.2), (5.05, -0.2), lw=1.0, ms=8, col="0.4")
    ax.text(4.2, -0.27, "flow", fontsize=7.4, color="0.35", ha="center", va="top")
    arr((10.7, 0), (10.7, 1), style="<|-|>", lw=0.6, ms=4.5)
    ax.text(10.83, 0.72, r"$R$", fontsize=8, va="center", ha="left")
    arr((11.2, 0), (11.2, beta), style="<|-|>", lw=0.6, ms=4.5)
    ax.text(11.33, beta / 2, r"$\beta R$", fontsize=8, va="center", ha="left")
    arr((0.75, 0), (0.75, 0.62), lw=0.7, ms=6)
    ax.text(0.62, 0.66, r"$r$", fontsize=8, va="bottom", ha="center")
    xa, xb = 2.0, 7.9  # pressure taps
    for xt in (xa, xb):
        ax.plot([xt, xt], [1.0, 1.36], color="0.2", lw=1.1, zorder=4)
    arr((xa, 1.25), (xb, 1.25), style="<|-|>", lw=0.6, ms=4.5)
    ax.text((xa + xb) / 2, 1.32, r"pressure drop $\Delta p$ over length $L$", fontsize=7.4, ha="center", va="bottom",
            color=ink)
    ax.text(9.9, -1.27, r"$\tau_w = \Delta p\,R/2L$", fontsize=7.6, ha="center", va="top", color=ink)
    fig.text(0.0, 0.882, "a", fontsize=11, fontweight="bold", ha="left", va="bottom")
    fig.text(0.03, 0.887, "What is measured", fontsize=8.5, ha="left", va="bottom")

    # ---- b: three laws, the same velocities
    xp, uc, laws = _equivalent_laws()
    lo, tr, hi = laws
    sty = [(lo, C["vermillion"], (0, (4, 1.6)), 1.3, "v", "lowest yield stress"), (tr, ink, "-", 1.5, None, "reference"),
           (hi, ochre, (0, (1, 1.2)), 1.6, "^", "highest yield stress")]
    rr = np.linspace(0, 1, 400)
    u_ref = v_noslip(rr, tr[None])[0][0] / uc
    up_ref = v_noslip(xp, tr[None])[0][0] / uc
    ab = fig.add_axes([0.508, 0.185, 0.155, 0.66])
    ad = fig.add_axes([0.676, 0.185, 0.078, 0.66], sharey=ab)
    ad.axvspan(-1, 1, color="0.9", lw=0, zorder=0)
    rows = []
    for th, col, ls, lw, mk, name in sty:
        uu = v_noslip(rr, th[None])[0][0] / uc
        dp = 100 * (v_noslip(xp, th[None])[0][0] / uc - up_ref)
        ab.plot(uu, rr, color=col, ls=ls, lw=lw)
        if mk is None:
            ad.plot([0, 0], [0, 1], color=col, lw=1.0)
        else:
            assert np.abs(dp).max() <= 1.0 + 1e-6, "a law of the overview figure leaves the noise band"
            ad.plot(100 * (uu - u_ref), rr, color=col, ls=ls, lw=0.9)
            ad.plot(dp, xp, mk, ms=3.6, color=col, mec="white", mew=0.4, zorder=6, clip_on=False)
        rows += [dict(panel="b", law=name, x=a_, y=b_, kind="u/u(0) against r/R") for a_, b_ in zip(uu[::8], rr[::8])]
        rows += [dict(panel="b", law=name, x=a_, y=b_, kind="difference from the reference at the eight points, % of u(0)")
                 for a_, b_ in zip(dp, xp)]
    ab.plot(up_ref, xp, "o", ms=3.9, mfc="white", mec=C["blue"], mew=1.1, zorder=6, clip_on=False)
    ab.set_xlim(0, 1.08)
    ab.set_ylim(0, 1.0)
    ab.set_xticks([0, 0.5, 1])
    ab.set_yticks([0, 0.5, 1])
    ab.set_xlabel(r"$u/u(0)$")
    ab.set_ylabel(r"$r/R$", labelpad=1)
    ad.set_xlim(-1.7, 1.7)
    ad.set_xticks([-1, 0, 1])
    ad.set_xlabel("difference\n(% of $u(0)$)", fontsize=7.5, linespacing=1.0)
    plt.setp(ad.get_yticklabels(), visible=False)
    ad.text(0.76, 0.2, "noise", fontsize=7, color="0.4", ha="center", va="center", rotation=90)
    ps.title(ab, "b", "Three laws, same velocities", dx=-24)

    # ---- c: their flow curves
    ac = fig.add_axes([0.838, 0.185, 0.157, 0.66])
    gw = (1 - tr[0]) ** (1 / tr[1])
    gd = gw * np.geomspace(0.01, 1, 200)
    out = {}
    for (th, col, ls, lw, mk, name), yy in zip(sty, (0.215, 0.125, 0.035)):
        tau = th[0] + np.exp(th[2]) * gd ** th[1]
        ac.plot(gd / gw, tau, color=col, ls=ls, lw=lw)
        rows += [dict(panel="c", law=name, x=a_, y=b_, kind="tau/tau_w against shear rate / wall shear rate")
                 for a_, b_ in zip((gd / gw)[::5], tau[::5])]
        d = 100 * (th[0] / tr[0] - 1)
        fc = float(flow_curve_log_rms(th[0], np.exp(th[2]), th[1], tr[0], 1.0, tr[1], 1.0)[0])
        out[name] = dict(beta=float(th[0]), n=float(th[1]), kappa=float(th[2]), tau_y_change_pct=float(d), flow_curve_rms=fc)
        lab = "reference" if mk is None else rf"$\tau_y$ ${d:+.0f}\%$"
        ac.text(0.97, yy, lab + rf", $n$ = {th[1]:.2f}", transform=ac.transAxes, fontsize=7, color=col, ha="right",
                va="center")
    ac.set_xscale("log")
    ac.set_xlim(0.01, 1)
    ac.set_ylim(0, 1.05)
    ac.set_xticks([0.01, 0.1, 1])
    ac.set_xticklabels(["0.01", "0.1", "1"])
    ac.set_yticks([0, 0.5, 1])
    ac.set_xlabel(r"shear rate $\dot\gamma/\dot\gamma_w$")
    ac.set_ylabel(r"stress $\tau/\tau_w$", labelpad=1)
    ps.title(ac, "c", "Yield stress differs", dx=-24)
    NUM["overview"] = dict(beta=0.5, n=0.55, m=8, noise=0.01, laws=out)
    ps.save(fig, OUT / "fig_overview")
    pd.DataFrame(rows).to_csv(OUT / "fig_overview_data.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------
def fig_problem():
    """Problem and data. (a) exact profile with and without slip; (b)-(d) data sets A, B, C vs their rheometer laws."""
    import matplotlib.pyplot as plt
    rows = []
    fig, axes = plt.subplots(1, 4, figsize=(ps.TEXT_W, 2.45), gridspec_kw=dict(wspace=0.46))
    fig.subplots_adjust(bottom=0.225)

    ax = axes[0]
    beta, phi = 0.35, 0.35
    th = np.array([[beta, 0.5, 0.0]])
    r = np.linspace(0, 1, 400)
    v0 = v_slip(r, np.c_[th, [[0.0]]])[0][0]
    vs = v_slip(r, np.c_[th, [[phi]]])[0][0]
    sc = v0[0]
    ax.axhspan(0, beta, color="0.9", lw=0, zorder=0)
    ax.plot(v0 / sc, r, color=C["black"], ls="--", lw=1.0)
    ax.plot(vs / sc, r, color=C["black"], ls="-", lw=1.1)
    xs = np.arange(8) / 7
    ax.plot(v_slip(xs, np.c_[th, [[phi]]])[0][0] / sc, xs, "o", ms=3.6, mfc="white", mec=C["blue"], mew=0.9,
            label="8 points", zorder=6, clip_on=False)
    ax.axhline(1.0, color="0.3", lw=1.8, zorder=1)
    ax.annotate("", xy=(0.0, 1.07), xytext=(phi, 1.07), arrowprops=dict(arrowstyle="<->", lw=0.6, shrinkA=0, shrinkB=0))
    ax.text(phi / 2, 1.09, r"$u_s$", ha="center", va="bottom", fontsize=7.5)
    rr = 0.74
    ax.text(np.interp(rr, r, v0) / sc - 0.09, rr, "no slip", ha="right", va="center", fontsize=7)
    rr = 0.93
    ax.text(np.interp(rr, r, vs) / sc + 0.1, rr, "wall slip", ha="left", va="center", fontsize=7)
    ax.text(0.05, 0.27, "unyielded plug", fontsize=7, va="center")
    ax.set_xlim(0, 1.55)
    ax.set_ylim(0, 1.2)
    ax.set_xlabel(r"$u/u_0(0)$")
    ax.set_ylabel(r"$r/R$")
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc="lower left", borderaxespad=0.2, handletextpad=0.1, fontsize=6.6, frameon=False)
    ps.title(ax, "a", "Model")

    ax = axes[1]
    prof, idx = pd.read_csv(EXP / "hadjarab2024_profiles.csv"), pd.read_csv(EXP / "hadjarab2024_profile_index.csv")
    g = idx[idx.material_id == "F1"].sort_values("dP_Pa")
    shades = ["#9ecae1", "#4292c6", "#08306b"]
    gs = []
    for col, (_, p) in zip(shades, g.iloc[[0, 3, 5]].iterrows()):
        d = prof[prof.profile_id == p.profile_id].sort_values("x")
        rr = np.linspace(0, 1, 300)
        u_ns = ph.hb_velocity(rr * p.R_m, p.tau_y_ref, p.K_ref, p.n_ref, p.R_m, p.G_Pa_per_m)
        u_ns_d = ph.hb_velocity(d.x.values * p.R_m, p.tau_y_ref, p.K_ref, p.n_ref, p.R_m, p.G_Pa_per_m)
        us = max(float(np.mean(d.u_m_per_s.values - u_ns_d)), 0.0)
        ax.plot(1e3 * d.u_m_per_s, d.x, "o", ms=1.7, color=col, mec="none", zorder=3)
        ax.plot(1e3 * u_ns, rr, ls="--", lw=0.8, color=col)
        ax.plot(1e3 * (u_ns + us), rr, ls="-", lw=0.9, color=col)
        gs.append(round(p.G_Pa_per_m / 1e3, 2))
        rows += [dict(panel="b", profile=p.profile_id, r_over_R=xi, value=ui, kind="measured u (m/s), digitized")
                 for xi, ui in zip(d.x, d.u_m_per_s)]
        rows += [dict(panel="b", profile=p.profile_id, r_over_R=xi, value=a, kind="rheometer, no slip") for xi, a in
                 zip(rr[::10], u_ns[::10])]
        rows += [dict(panel="b", profile=p.profile_id, r_over_R=xi, value=a + us, kind="rheometer + fitted uniform slip")
                 for xi, a in zip(rr[::10], u_ns[::10])]
    NUM["fig1_lab1_G_kPa_per_m"] = gs
    ax.set_xlabel(r"$u$ (mm/s)")
    ax.set_ylim(0, 1.0)
    ax.set_xlim(0, 60)
    ax.set_yticks([0, 0.5, 1])
    ps.title(ax, "b", "Data set A (F1)")

    ax = axes[2]
    p2, i2 = pd.read_csv(EXP / "peixinho2004_profiles.csv"), pd.read_csv(EXP / "peixinho2004_profile_index.csv")
    cols = {"P1_fig2_2": C["vermillion"], "P2_fig2_3a": "#9ecae1", "P2_fig2_3b": "#4292c6", "P2_fig2_3c": "#08306b"}
    labs = {"P1_fig2_2": "P1", "P2_fig2_3a": "P2a", "P2_fig2_3b": "P2b", "P2_fig2_3c": "P2c"}
    for _, p in i2.iterrows():
        d = p2[p2.profile_id == p.profile_id].sort_values("x")
        rr = np.linspace(0, 1, 300)
        u = ph.hb_velocity(rr * p.R_m, p.tau_y_ref, p.K_ref, p.n_ref, p.R_m, 2 * p.tau_w / p.R_m) / p.U_used
        col = cols[p.profile_id]
        ax.plot(d.u_over_U, d.x, "o", ms=1.7, color=col, mec="none", zorder=3)
        ax.plot(u, rr, ls="--", lw=0.8, color=col, label=labs[p.profile_id])
        rows += [dict(panel="c", profile=p.profile_id, r_over_R=xi, value=ui, kind="measured u/U, digitized")
                 for xi, ui in zip(d.x, d.u_over_U)]
        rows += [dict(panel="c", profile=p.profile_id, r_over_R=xi, value=ui, kind="rheometer law, no slip, u/U")
                 for xi, ui in zip(rr[::10], u[::10])]
    ax.set_xlabel(r"$u/U$")
    ax.set_xlim(0, 1.85)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc="lower left", ncol=1, handlelength=1.5, fontsize=6.6, frameon=False)
    ps.title(ax, "c", "Data set B")

    ax = axes[3]
    p3, i3 = pd.read_csv(EXP / "garciablanco2023_profiles.csv"), pd.read_csv(EXP / "garciablanco2023_profile_index.csv")
    for pid, col, lab in (("C1_dP764", C["blue"], "C1"), ("C3_dP4751", C["vermillion"], "C3")):
        p = i3.set_index("profile_id").loc[pid]
        d = p3[p3.profile_id == pid]
        rr = np.linspace(0, 1, 300)
        u = ph.hb_velocity(rr * p.R_m, p.tau_y_ref, p.K_ref, p.n_ref, p.R_m, p.G_Pa_per_m)
        ax.plot(d.u_m_per_s, d.x, "o", ms=1.7, color=col, mec="none", zorder=3)
        ax.plot(u, rr, ls="--", lw=0.8, color=col)
        ax.plot([], [], ls="--", lw=0.8, marker="o", ms=2.2, mec="none", color=col, label=lab)
        rows += [dict(panel="d", profile=pid, r_over_R=xi, value=ui, kind="measured u (m/s), digitized, both halves")
                 for xi, ui in zip(d.x, d.u_m_per_s)]
        rows += [dict(panel="d", profile=pid, r_over_R=xi, value=ui, kind="rheometer (CHPP) law, no slip, u (m/s)")
                 for xi, ui in zip(rr[::10], u[::10])]
    ax.set_xlabel(r"$u$ (m/s)")
    ax.set_xlim(0, 1.1)
    ax.set_ylim(0, 1.0)
    ax.set_yticks([0, 0.5, 1])
    ax.legend(loc="lower left", handlelength=1.5, fontsize=6.6, frameon=False)
    ps.title(ax, "d", "Data set C")
    for a in axes[1:]:
        a.set_ylabel(r"$r/R$", labelpad=1)
    k = "0.25"
    handles = [Line2D([], [], ls="none", marker="o", ms=2.6, mec="none", color=k),
               Line2D([], [], ls="--", lw=0.9, color=k), Line2D([], [], ls="-", lw=0.9, color=k)]
    fig.legend(handles, ["measured (digitized)", "rheometer law, no slip", "rheometer law with a uniform slip velocity"],
               loc="lower center", bbox_to_anchor=(0.6, -0.035), ncol=3, frameon=False, fontsize=7, handlelength=2.2,
               columnspacing=1.4)
    ps.save(fig, OUT / "fig_problem")
    pd.DataFrame(rows).to_csv(OUT / "fig_problem_data.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------
def fig_bounds():
    """Identifiability. (a) Cramer-Rao bounds vs plug fraction; (b) per-bin RMS errors of LS, MAP, network vs bound."""
    import matplotlib.pyplot as plt
    beta_crit = 5 / 7  # m = 8 uniform sensors incl. centre and wall: above this, < 2 sensors in the sheared layer
    betas = np.linspace(0.04, 0.71, 135)
    cr = pd.DataFrame([crlb(b, 0.55, 8, noise=0.01, layout="uniform", noise_ref="uc") for b in betas])
    cr = cr[cr.identifiable]
    betas96 = np.linspace(0.04, 0.975, 188)
    cr96 = pd.DataFrame([crlb(b, 0.55, 96, noise=0.01, layout="uniform", noise_ref="uc") for b in betas96])
    cr96 = cr96[cr96.identifiable]
    fig, axes = plt.subplots(1, 2, figsize=(ps.TEXT_W, 2.15), gridspec_kw=dict(wspace=0.27))
    ax = axes[0]
    grey = "0.45"
    ax.plot(cr.beta, cr.tau_y_rel_sd, color=grey, lw=1.0, ls="-")
    ax.plot(cr.beta, cr.sd_n / 0.55, color=grey, lw=1.0, ls="--")
    ax.plot(cr.beta, cr.flowcurve_sd, color=C["black"], lw=1.6)
    k96 = cr96.beta <= 0.86
    bb = np.linspace(0.05, 0.5, 60)                      # the compact form of the yield-stress bound (text)
    for m_, col_ in ((8, grey), (96, C["vermillion"])):
        ax.plot(bb, 17 * (1 - bb) * 0.01 / (0.55 * bb * np.sqrt(m_)), color=col_, lw=1.3, ls=(0, (1, 1.6)), zorder=6)
    ax.plot(cr96.beta[k96], cr96.tau_y_rel_sd[k96], color=C["vermillion"], lw=0.9, ls="-")
    ax.plot(cr96.beta[k96], cr96.flowcurve_sd[k96], color=C["vermillion"], lw=1.4)
    handles = [Line2D([], [], color=grey, lw=1.0, label=r"yield stress $\tau_y$"),
               Line2D([], [], color=grey, lw=1.0, ls="--", label=r"flow index $n$"),
               Line2D([], [], color=C["black"], lw=1.6, label="flow curve"),
               Line2D([], [], color=C["black"], lw=3.0, label="8 points"),
               Line2D([], [], color=C["vermillion"], lw=3.0, label="96 points")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.47, 1.0), ncol=2, fontsize=6.5, handlelength=1.9,
              columnspacing=1.2, labelspacing=0.35)
    ax.axvspan(beta_crit, 0.9, color="0.9", lw=0, zorder=0)
    ax.text(0.805, 0.35, "8 points: fewer than\n3 informative points", rotation=90, ha="center", va="center", fontsize=6.0,
            color="0.3", linespacing=1.0)
    _logy(ax, 0.005, 5.0)
    ax.set_xlim(0, 0.88)
    ax.set_xlabel(r"Dimensionless plug radius $\beta=\tau_y/\tau_w$")
    ax.set_ylabel("Lower bound on std. deviation")
    ax.text(0.035, 0.035, "Cramér–Rao bounds\n" + r"$n=0.55$, 1% noise", transform=ax.transAxes, fontsize=6.3, color="0.3",
            linespacing=1.05)
    ps.title(ax, "a", "Small plugs leave the yield stress open")
    for b in (0.05, 0.1, 0.2, 0.3, 0.5, 0.65):
        for m_ in (8, 24, 96):
            q = crlb(b, 0.55, m_, layout="uniform", noise_ref="uc")
            NUM[f"crlb_m{m_}_beta{b}"] = {k: round(float(q[k]), 4) for k in ("tau_y_rel_sd", "sd_n", "flowcurve_sd")}

    ax = axes[1]
    hyb0 = pd.read_csv(ROOT / "results" / "hybrid" / "hybrid_synthetic.csv")
    test = hyb0[(hyb0.generator == "conf_noslip") & (hyb0.method == "network (λ*)")].set_index("condition_id")
    test = test.assign(beta=test.tau_y / test.tau_w)[["beta", "n"]]  # the 500 test conditions (true parameters)
    bound = {cid: crlb(r.beta, r.n, 8, noise=0.01, layout="uniform", noise_ref="uc").get("flowcurve_sd", np.inf)
             for cid, r in test.iterrows()}
    hyb = pd.read_csv(ROOT / "results" / "hybrid" / "hybrid_synthetic.csv")
    hyb = hyb[hyb.generator == "conf_noslip"]
    pc = pd.read_csv(ROOT / "results" / "conf_noslip" / "per_case_predictions_test.csv")
    ls = pc[(pc.method == "NLS (3-start)") & (pc.m == 8) & (pc.noise == 0.01)]
    series = {"nls": ls[["condition_id", "err_flowcurve_logrms"]],
              "map": hyb[hyb.method == "MAP-NLS, 3 starts"][["condition_id", "err_flowcurve_logrms"]],
              "netphys": hyb[hyb.method == "network (λ*)"][["condition_id", "err_flowcurve_logrms"]]}
    edges = np.array([0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.85])
    mids = 0.5 * (edges[1:] + edges[:-1])
    out = []
    for key, d in series.items():
        assert len(d) == 500, key
        d = d.assign(beta=test.loc[d.condition_id, "beta"].values, bin=lambda q: np.digitize(q.beta, edges[1:-1]))
        v = d.groupby("bin").err_flowcurve_logrms.apply(_rms).reindex(range(len(mids)))
        col, mk, lsty, lab_ = ps.METHOD[key]
        ax.plot(mids, v.values, color=col, marker=mk, ls=lsty, ms=3.4, lw=1.0, label=lab_,
                mfc="white" if key == "nls" else col, mew=0.9)
        out += [dict(panel="b", series=lab_, beta_mid=m_, rms_err=e_) for m_, e_ in zip(mids, v.values)]
        NUM[f"fig2b_rms_{key}"] = [round(float(x), 4) for x in v.values]
    # posterior mean under the exact training distribution (src/bayes_reference.py), the target of the network
    br = pd.read_csv(ROOT / "results" / "bayes_reference" / "per_case.csv")
    br = br[(br.generator == "conf_noslip") & (br.method == "posterior mean, exact prior")]
    assert len(br) == 500
    br = br.assign(bin=np.digitize(br.beta, edges[1:-1]))
    vp = br.groupby("bin").err_flowcurve_logrms.apply(_rms).reindex(range(len(mids)))
    ax.plot(mids, vp.values, color=C["purple"], marker="x", ls=(0, (1, 1.2)), ms=3.4, lw=1.0, mew=0.9,
            label="Exact Bayes (posterior mean)")
    out += [dict(panel="b", series="Posterior mean, exact prior", beta_mid=m_, rms_err=e_) for m_, e_ in zip(mids, vp.values)]
    NUM["fig2b_rms_postmean"] = [round(float(x), 4) for x in vp.values]
    tb = pd.DataFrame(dict(beta=test.beta.values, b=[bound[c] for c in test.index]))
    tb["bin"] = np.digitize(tb.beta, edges[1:-1])
    vb = tb.groupby("bin").b.apply(_rms).reindex(range(len(mids)))
    ok = np.isfinite(vb.values) & (mids < 0.65)
    ax.plot(mids[ok], vb.values[ok], color=C["black"], lw=1.6, label="Cramér–Rao bound", zorder=1)
    out += [dict(panel="b", series="Cramér–Rao bound (RMS over the bin's test conditions)", beta_mid=m_, rms_err=e_)
            for m_, e_ in zip(mids, vb.values)]
    NUM["fig2b_rms_bound"] = [round(float(x), 4) for x in vb.values]
    NUM["fig2b_bins"] = edges.tolist()
    NUM["fig2b_n_per_bin"] = tb.groupby("bin").size().tolist()
    NUM["test_share_rank_deficient"] = round(float(np.mean(~np.isfinite(tb.b))), 3)
    ax.axvspan(beta_crit, 0.9, color="0.9", lw=0)
    _logy(ax, 0.005, 0.2)
    ax.set_xlim(0, 0.88)
    ax.set_xlabel(r"Dimensionless plug radius $\beta=\tau_y/\tau_w$")
    ax.set_ylabel(r"RMS flow-curve error $\epsilon_{\mathrm{fc}}$")
    ax.legend(loc="lower left", fontsize=6.5)
    ps.title(ax, "b", "A prior buys accuracy beyond the bound")
    ps.save(fig, OUT / "fig_bounds")
    keep = ["beta", "n", "m", "tau_y_rel_sd", "sd_n", "flowcurve_sd"]
    pd.concat([cr[keep].assign(panel="a"), cr96[keep].assign(panel="a"), pd.DataFrame(out)],
              ignore_index=True).to_csv(OUT / "fig_bounds_data.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------
def fig_points_noise():
    """Synthetic benchmark: flow-curve error vs number of sensors, two generators x two noise levels."""
    import matplotlib.pyplot as plt
    keymap = {"NLS": "nls", "MAP-NLS": "map", "MLP": "net", "MLP + physics loss": "netphys"}
    df = pd.concat([pd.read_csv(ROOT / "results" / f"conf_{kind}_{g}" / "grid_summary.csv").assign(generator=g)
                    for g in ("noslip", "slip") for kind in ("grid", "dense")], ignore_index=True)
    panels = [("noslip", 0.01, "No slip, 1% noise"), ("noslip", 0.05, "No slip, 5% noise"),
              ("slip", 0.01, "Slip, 1% noise"), ("slip", 0.05, "Slip, 5% noise")]
    fig, axes = plt.subplots(1, 4, figsize=(ps.TEXT_W, 2.0), sharey=True, gridspec_kw=dict(wspace=0.08))
    rows = []
    for k, (ax, (gen, nl, title)) in enumerate(zip(axes, panels)):
        g = df[(df.generator == gen) & (df.noise == nl)]
        for meth, key in keymap.items():
            col, mk, ls, lab = ps.METHOD[key]
            h = g[g.method == meth].sort_values("m")
            dx = {"nls": 0.94, "map": 0.98, "net": 1.02, "netphys": 1.06}[key]
            y, lo, hi = h.err_flowcurve_logrms_median, h.err_flowcurve_logrms_lo, h.err_flowcurve_logrms_hi
            ax.errorbar(h.m * dx, y, yerr=[y - lo, hi - y], color=col, marker=mk, ls=ls, lw=0.9, ms=3.0,
                        elinewidth=0.6, capsize=0, label=lab, mfc="white" if key in ("nls", "net") else col, mew=0.8)
            rows += [dict(panel="abcd"[k], generator=gen, noise=nl, method=lab, m=m_, median=a, ci_lo=b, ci_hi=c)
                     for m_, a, b, c in zip(h.m, y, lo, hi)]
        ax.set_xscale("log")
        ax.set_xticks([4, 8, 24, 96])
        ax.set_xticklabels(["4", "8", "24", "96"])
        ax.xaxis.set_minor_locator(FixedLocator([6, 12, 48]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(3.3, 118)
        ax.set_xlabel(r"Measurement points $m$")
        ps.title(ax, "abcd"[k], title)
    NUM["fig3_medians"] = [dict(generator=r["generator"], noise=r["noise"], method=r["method"], m=int(r["m"]),
                                median=round(float(r["median"]), 4), lo=round(float(r["ci_lo"]), 4),
                                hi=round(float(r["ci_hi"]), 4)) for r in rows]
    _logy(axes[0], 0.004, 0.25)
    axes[0].text(100, 0.036, "networks level off", fontsize=6.0, color="0.3", ha="right", va="bottom", style="italic")
    axes[0].text(4.0, 0.0062, "fits keep improving", fontsize=6.0, color="0.3", ha="left", va="center", style="italic")
    axes[0].annotate("", xy=(60, 0.0072), xytext=(24, 0.0062),
                     arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.4", mutation_scale=6))
    axes[0].set_ylabel(r"Median flow-curve error $\epsilon_{\mathrm{fc}}$")
    h_, l_ = axes[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.03), handlelength=2.2)
    ps.save(fig, OUT / "fig_points_noise")
    pd.DataFrame(rows).to_csv(OUT / "fig_points_noise_data.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------
def _real_per_profile():
    """Per-profile flow-curve errors on measured data (m = 8; the network is the average of its three copies),
    from src.measured_summary."""
    d = pd.read_csv(ROOT / "results" / "measured" / "per_profile.csv")
    pick = {"No-slip network": "noslip_net", "Slip network": "slip_net", "MAP, slip model": "map_slip",
            "LS, slip model": "ls_slip", "No-slip network, wall velocity subtracted": "noslip_net_corrected",
            "Prior mean, no data (slip prior)": "prior_mean"}
    d = d[d.method.isin(pick)].assign(series=lambda q: q.method.map(pick), material_id=lambda q: q.fluid,
                                      err_flowcurve_logrms=lambda q: q.err)
    return d[["series", "material_id", "profile_id", "err_flowcurve_logrms", "tau_y_hat", "K_hat", "n_hat"]]


def fig_experiments():
    """Real data from three laboratories: per-profile errors and per-fluid medians."""
    import matplotlib.pyplot as plt
    pp = _real_per_profile()
    series = [("noslip_net", "No-slip network", C["green"], "^", "white"),
              ("noslip_net_corrected", "No-slip network, wall velocity subtracted", C["green"], "v", "white"),
              ("slip_net", "Slip network", C["green"], "^", C["green"]),
              ("map_slip", "MAP fit, slip model", C["orange"], "D", C["orange"]),
              ("ls_slip", "LS fit, slip model", C["blue"], "o", "white")]
    fluids = ["F1", "F2", "F3", "P1", "P2", "C1", "C2", "C3"]
    xpos = {f: i + (0.6 if f[0] in "PC" else 0.0) + (0.6 if f[0] == "C" else 0.0) for i, f in enumerate(fluids)}
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(ps.TEXT_W, 4.75), sharex=True,
                                 gridspec_kw=dict(hspace=0.16, height_ratios=[1.0, 0.56]))
    rng = np.random.default_rng(0)
    rows, med = [], {}
    for k, (key, lab, col, mk, fc) in enumerate(series):
        off = (k - 2) * 0.155
        g = pp[pp.series == key]
        for f in fluids:
            h = g[g.material_id == f]
            if h.empty:
                continue
            x0 = xpos[f] + off
            med[(key, f)] = float(h.err_flowcurve_logrms.median())
            if len(h) > 1:  # individual profiles (small, faint); P1 has one profile, shown by its median symbol only
                ax.plot(x0 + rng.uniform(-0.035, 0.035, len(h)), h.err_flowcurve_logrms, ls="none", marker=mk, ms=2.4,
                        color=col, mfc=fc, mew=0.45, alpha=0.45, zorder=2)
            ax.plot(x0, med[(key, f)], ls="none", marker=mk, ms=6.0, color=col, mfc=fc, mew=1.1, zorder=4)
            rows += [dict(series=lab, fluid=f, profile=pid, err=v) for pid, v in zip(h.profile_id, h.err_flowcurve_logrms)]
            rows.append(dict(series=lab, fluid=f, profile="median", err=med[(key, f)]))
        ax.plot([], [], ls="none", marker=mk, ms=5, color=col, mfc=fc, mew=1.0, label=lab)
    pm = pp[pp.series == "prior_mean"].groupby("material_id").err_flowcurve_logrms.median()
    for f in fluids:  # what the training prior alone gives, without any velocity data
        ax.plot([xpos[f] - 0.42, xpos[f] + 0.42], [pm[f], pm[f]], color="0.55", lw=0.8, ls=(0, (3, 2)), zorder=1)
        rows.append(dict(series="Prior mean, no data", fluid=f, profile="median", err=float(pm[f])))
    ax.plot([], [], color="0.55", lw=0.8, ls=(0, (3, 2)), label="Prior mean, no velocity data")
    for f in ("F1", "F2", "F3"):  # same network, same profiles, before and after subtracting the wall velocity
        a, b = med[("noslip_net", f)], med[("noslip_net_corrected", f)]
        ax.annotate("", xy=(xpos[f] - 0.155, b), xytext=(xpos[f] - 0.31, a),
                    arrowprops=dict(arrowstyle="-|>", lw=0.6, color="0.3", mutation_scale=6, shrinkA=4.5, shrinkB=4.5))
    NUM["fig4_medians"] = {f"{k}|{f}": round(v, 4) for (k, f), v in med.items()}
    ax.text(1.0, 6.2, "Data set A\n(wall slip)", ha="center", va="top", fontsize=7.5, linespacing=1.05)
    ax.text(4.1, 6.2, "Data set B\n(no slip visible at the wall)", ha="center", va="top", fontsize=7.5, linespacing=1.05)
    ax.text(7.2, 6.2, "Data set C\n(no slip visible at the wall)", ha="center", va="top", fontsize=7.5, linespacing=1.05)
    ax.text(7.7, 0.0125, "C2, C3: rheometer law does not\nreproduce the measured profiles", ha="center", va="bottom",
            fontsize=6.3, color="0.35")
    _logy(ax, 0.01, 8.0)
    ax.set_ylabel(r"Flow-curve error $\epsilon_{\mathrm{fc}}$" + "\nagainst the rheometer")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, columnspacing=1.2, handletextpad=0.3)
    ps.panel_letter(ax, "a", dx=-44)
    NUM["fig_experiments_prior_mean"] = {f: round(float(pm[f]), 4) for f in fluids}
    # (b) how far each network is from the exact posterior mean under its own training model
    bm = pd.read_csv(ROOT / "results" / "bayes_measured" / "per_profile.csv")
    bser = [("noslip", "as measured", "noslip_net", -0.31), ("noslip", "wall velocity subtracted", "noslip_net_corrected", -0.155),
            ("slip", "as measured", "slip_net", 0.0)]
    sty = {k: (col, mk, fc) for k, _, col, mk, fc in series}
    dist = {}
    for model, inputs, key, off in bser:
        q = bm[(bm.model == model) & (bm.inputs == inputs)]
        col, mk, fc = sty[key]
        for f in fluids:
            h = q[q.fluid == f]
            if h.empty or f.startswith("P"):
                continue
            x0 = xpos[f] + off
            dist[(key, f)] = float(h.dist_network_to_posterior_mean.median())
            if len(h) > 1:
                bx.plot(x0 + rng.uniform(-0.035, 0.035, len(h)), h.dist_network_to_posterior_mean, ls="none", marker=mk,
                        ms=2.4, color=col, mfc=fc, mew=0.45, alpha=0.45, zorder=2)
            bx.plot(x0, dist[(key, f)], ls="none", marker=mk, ms=6.0, color=col, mfc=fc, mew=1.1, zorder=4)
            left = key == "noslip_net_corrected"
            above = key == "noslip_net" and f.startswith("C")
            bx.text(x0 + (0.0 if above else -0.1 if left else 0.1), dist[(key, f)] * (1.32 if above else 1.0),
                    f"{100 * dist[(key, f)]:.0f}%" if dist[(key, f)] >= 0.095 else f"{100 * dist[(key, f)]:.1f}%",
                    fontsize=6.3, color=col, va="bottom" if above else "center",
                    ha="center" if above else "right" if left else "left", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.8))
            rows.append(dict(series=f"distance to exact posterior mean, {key}", fluid=f, profile="median",
                             err=dist[(key, f)]))
    bx.text(4.1, 0.03, "profiles outside the velocity\nrange of the training prior:\nno exact reference", ha="center",
            va="center", fontsize=6.5, color="0.35", linespacing=1.1)
    for a_ in (ax, bx):
        a_.axvline(2.8, color="0.6", lw=0.6)
        a_.axvline(5.4, color="0.6", lw=0.6)
    _logy(bx, 0.005, 0.4)
    bx.set_ylabel("Distance of the network\nfrom exact Bayes")
    bx.set_xticks([xpos[f] for f in fluids])
    bx.set_xticklabels(["Fluid " + f for f in fluids])
    bx.xaxis.set_minor_locator(NullLocator())
    bx.tick_params(axis="x", which="both", top=False, length=0)
    ax.tick_params(axis="x", which="both", length=0)
    bx.set_xlim(-0.55, 8.75)
    ps.panel_letter(bx, "b", dx=-44)
    NUM["fig_experiments_distance"] = {f"{k}|{f}": round(v, 4) for (k, f), v in dist.items()}
    ps.save(fig, OUT / "fig_experiments")
    pd.DataFrame(rows).to_csv(OUT / "fig_experiments_data.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------
def _flowcurve_estimates():
    """Per-profile estimates (m = 8) of the networks (three copies averaged), the slip-model fits and the gradient
    method on measured data, from src.measured_summary."""
    d = pd.read_csv(ROOT / "results" / "measured" / "per_profile.csv")
    pick = {"No-slip network": "noslip_net", "Slip network": "slip_net", "MAP, slip model": "map_slip",
            "LS, slip model": "ls_slip", "Gradient method": "gradient"}
    d = d[d.method.isin(pick)].assign(series=lambda q: q.method.map(pick), err_flowcurve_logrms=lambda q: q.err)
    d["material_id"] = d.fluid.where(d.set != "C", "GB_" + d.fluid)
    return d[["series", "material_id", "profile_id", "tau_y_hat", "K_hat", "n_hat", "err_flowcurve_logrms"]]


def _fig_flowcurves(gels, name, ncols, height):
    """Measured flow curves: rheometer law against the estimates for one representative profile per gel (the profile with
    the median error of the slip network), over the shear-rate window the pipe probes; last panel: measured wall
    velocity against wall shear stress in data set A."""
    import matplotlib.pyplot as plt
    from src.expert_checks import X8, gradient_method, measured
    from src.metrics import wall_shear_rate
    est = _flowcurve_estimates()
    prof = {p["profile_id"]: p for p in measured()}
    nrows = int(np.ceil((len(gels) + 1) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ps.TEXT_W, height), gridspec_kw=dict(wspace=0.42, hspace=0.62))
    axes = np.atleast_1d(axes).ravel()
    sty = [("noslip_net", "No-slip network", C["green"], (0, (1.2, 1.2)), 1.0),
           ("slip_net", "Slip network", C["green"], "-", 1.3),
           ("map_slip", "MAP fit, slip model", C["orange"], "--", 1.1),
           ("ls_slip", "LS fit, slip model", C["blue"], "-.", 1.0),
           ("gradient", "Gradient method", "0.45", (0, (4, 1.5, 1, 1.5)), 1.0)]
    rows = []
    letters = "abcdefgh"
    for k, (gel, label) in enumerate(gels):
        ax = axes[k]
        sn = est[(est.series == "slip_net") & (est.material_id == gel)]
        per = sn.groupby("profile_id").err_flowcurve_logrms.mean().sort_values()
        pid = per.index[(len(per) - 1) // 2]
        p = prof[pid]
        gw = float(wall_shear_rate(p["ty"], p["K"], p["n"], p["tau_w"]))
        gd = np.geomspace(gw / 100, gw, 60)
        ax.plot(gd, p["ty"] + p["K"] * gd ** p["n"], color=C["black"], lw=1.6, label="Rheometer law", zorder=5)
        rows += [dict(panel=letters[k], series="rheometer", profile=pid, gd=a, tau=b)
                 for a, b in zip(gd, p["ty"] + p["K"] * gd ** p["n"])]
        for key, lab, col, ls, lw in sty:
            q = est[(est.series == key) & (est.profile_id == pid)]
            if q.empty or (key == "noslip_net" and not gel.startswith("F")):
                continue
            if not np.isfinite(q.tau_y_hat.iloc[0]):
                continue
            r = q.iloc[0]
            tau = r.tau_y_hat + r.K_hat * gd ** r.n_hat
            ax.plot(gd, tau, color=col, ls=ls, lw=lw, zorder=4)
            rows += [dict(panel=letters[k], series=key, profile=pid, gd=a, tau=b) for a, b in zip(gd, tau)]
        _, pts = gradient_method(X8, p["u"](X8), p["R"], p["tau_w"])
        kk = pts["keep"]
        ax.plot(pts["gd"][kk], pts["tau"][kk], ls="none", marker="o", ms=3.2, color="0.45", mfc="white", mew=0.8, zorder=6)
        rows += [dict(panel=letters[k], series="gradient points", profile=pid, gd=a, tau=b)
                 for a, b in zip(pts["gd"][kk], pts["tau"][kk])]
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(gw / 150, gw * 1.5)
        ax.set_xlabel(r"Shear rate $\dot\gamma$ (s$^{-1}$)")
        if k % ncols == 0:
            ax.set_ylabel(r"Shear stress $\tau$ (Pa)")
        ps.title(ax, letters[k], label)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if f"{v:.1g}"[0] in "25" else ""))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    # slip law
    ax = axes[len(gels)]
    from src.expert_checks import OUT as EOUT
    pts = pd.read_csv(EOUT / "slip_points.csv")
    law = pd.read_csv(EOUT / "slip_law.csv").set_index("material_id")
    for (gel, mk), col in zip((("F1", "o"), ("F2", "s"), ("F3", "D")), (C["vermillion"], C["blue"], C["purple"])):
        q = pts[pts.material_id == gel]
        xx = q.tau_w / q.tau_y
        ax.plot(xx, 1e3 * q.u_wall, ls="none", marker=mk, ms=3.6, color=col, mfc=col, mew=0.6,
                label=f"{gel}, slope {law.loc[gel, 'exponent']:.1f}")
        xs = np.geomspace(xx.min(), xx.max(), 20)
        ax.plot(xs, 1e3 * law.loc[gel, "prefactor"] * (xs * q.tau_y.iloc[0]) ** law.loc[gel, "exponent"], color=col,
                lw=0.8)
        rows += [dict(panel=letters[len(gels)], series=gel, profile=a, gd=b, tau=c)
                 for a, b, c in zip(q.profile_id, xx, q.u_wall)]
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Wall shear stress / yield stress, $\tau_w/\tau_y$")
    ax.set_ylabel("Wall velocity (mm/s)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(FuncFormatter(lambda v, _: f"{v:g}" if v in (2, 3, 5) else ""))
    ax.yaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20, 50]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(1.5, 80)
    ps.title(ax, letters[len(gels)], "Slip rises faster than linearly")
    ax.legend(loc="upper left", handlelength=1.0, handletextpad=0.3, borderaxespad=0.2, fontsize=6.5)
    for a in axes[len(gels) + 1:]:
        a.axis("off")
    handles = [Line2D([], [], color=C["black"], lw=1.6, label="Rheometer law")]
    handles += [Line2D([], [], color=col, ls=ls, lw=lw, label=lab) for key, lab, col, ls, lw in sty]
    handles.append(Line2D([], [], ls="none", marker="o", ms=3.2, color="0.45", mfc="white", mew=0.8,
                          label="Gradient-method points"))
    fig.legend(handles=handles, loc="lower center", ncol=4 if ncols < 4 else 7, bbox_to_anchor=(0.5, 0.0),
               columnspacing=1.0, handlelength=2.2, handletextpad=0.4, fontsize=6.8)
    fig.subplots_adjust(bottom=0.26 if nrows == 1 else 0.165)
    ps.save(fig, OUT / name)
    pd.DataFrame(rows).to_csv(OUT / f"{name}_data.csv", index=False)


def fig_flowcurves():
    _fig_flowcurves([("F1", "F1, slip"), ("F3", "F3, slip"), ("P2", "P2"), ("GB_C1", "C1"), ("GB_C3", "C3 (reference inconsistent)")],
                    "fig_flowcurves", 3, 4.9)


# ----------------------------------------------------------------------------------------------------------------
def slip_bound(beta, m, n=0.55, phi=0.5, noise=0.01):
    """Cramer-Rao bound on the relative standard deviation of the yield stress when the slip velocity is a fourth
    unknown: m points from the axis to the wall, noise as a fraction of the centreline velocity."""
    x = np.arange(m) / (m - 1)
    th = np.array([[beta, n, 0.0, phi]])
    J = v_slip(x, th)[1][0]
    uc = v_slip(np.zeros(1), th)[0][0, 0]
    cov = np.linalg.inv(J.T @ J / (noise * uc) ** 2)
    return float(np.sqrt(cov[0, 0]) / beta)


def _yield_ratios():
    """Yield stress of each measured profile over the rheometer value: LS on eight points, LS on all digitized
    points, and the slip network on eight points (results/measured, results/measured_dense)."""
    d8 = pd.read_csv(ROOT / "results" / "measured" / "per_profile.csv")
    dn = pd.read_csv(ROOT / "results" / "measured_dense" / "per_profile.csv")
    dn = dn[dn.input == "native"]
    out = []
    for key, df, meth in (("ls8", d8, "LS, slip model"), ("lsall", dn, "LS, slip model"), ("net8", d8, "Slip network")):
        q = df[df.method == meth]
        out.append(pd.DataFrame(dict(series=key, fluid=q.fluid.values, profile=q.profile_id.values,
                                     beta=(q.tau_y_ref / q.tau_w).values, ratio=(q.tau_y_hat / q.tau_y_ref).values)))
    return pd.concat(out, ignore_index=True)


def fig_yieldstress():
    """Measured profiles: the yield stress that one profile gives, by fluid and against the bound."""
    import matplotlib.pyplot as plt
    r = _yield_ratios()
    fluids = ["F1", "F2", "F3", "P1", "P2", "C1", "C2", "C3"]
    xpos = {f: i + (0.6 if f[0] in "PC" else 0.0) + (0.6 if f[0] == "C" else 0.0) for i, f in enumerate(fluids)}
    series = [("ls8", "LS fit, 8 points", C["blue"], "o", "white", -0.22),
              ("lsall", "LS fit, all digitized points", C["blue"], "o", C["blue"], 0.0),
              ("net8", "Slip network, 8 points", C["green"], "^", C["green"], 0.22)]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(ps.TEXT_W, 2.85), gridspec_kw=dict(wspace=0.34, width_ratios=[1.3, 1.0]))
    rng = np.random.default_rng(0)
    for key, lab, col, mk, fc, off in series:
        q = r[r.series == key]
        ax.plot([xpos[f] + off for f in q.fluid] + rng.uniform(-0.05, 0.05, len(q)), q.ratio, ls="none", marker=mk,
                ms=3.4, color=col, mfc=fc, mew=0.7, zorder=3, label=lab)
    ax.axhline(1.0, color="0.45", lw=0.7, zorder=1)
    # scatter that the digitization uncertainty alone gives to one profile (+/- one standard deviation, about the
    # mean of the eight-point estimates of the fluid); data sets A and B, python -m src.sensitivity yield
    S = ROOT / "results" / "sensitivity"
    sd = pd.read_csv(S / "digitization_mc_yield_by_fluid.csv").set_index("material_id").sd_from_digitization.to_dict()
    sd["P1"] = float(pd.read_csv(S / "digitization_mc_yield_per_profile.csv").set_index("material_id").loc["P1", "sd"])
    for f, v in sd.items():
        c = float(r[(r.series == "ls8") & (r.fluid == f)].ratio.mean())
        ax.errorbar([xpos[f] - 0.42], [c], yerr=[[min(v, c)], [v]], color="0.2", lw=0.9, capsize=1.8, capthick=0.9, zorder=2,
                    label="Digitization uncertainty alone, ±1 s.d." if f == "F1" else None)
    ax.set_xticks([xpos[f] for f in fluids])
    ax.set_xticklabels(fluids)
    ax.set_xlim(-0.75, xpos["C3"] + 0.6)
    ax.set_ylim(-0.3, 5.6)
    ax.set_ylabel("Yield stress from one profile\nover the rheometer value")
    ax.legend(loc="upper left", handletextpad=0.2, borderaxespad=0.3)
    ax.axvspan(xpos["C2"] - 0.5, xpos["C3"] + 0.6, color="0.93", lw=0, zorder=0)
    ax.text((xpos["C2"] + xpos["C3"]) / 2 + 0.05, 5.42, "rheometer law\ndoes not match\nthe pipe flow", ha="center", va="top",
            fontsize=5.6, color="0.3", linespacing=1.05)
    ps.title(ax, "a", "One fluid, many yield stresses", dx=-34)
    # (b) the error of the same least-squares estimates against the plug radius and the bound
    b = np.geomspace(0.03, 0.62, 60)
    lines = [("no slip, 8 points", [crlb(v, 0.55, 8, layout="uniform", noise_ref="uc")["tau_y_rel_sd"] for v in b], "0.55", "-"),
             ("slip unknown, 8 points", [slip_bound(v, 8) for v in b], "k", "-"),
             ("slip unknown, 96 points", [slip_bound(v, 96) for v in b], "k", (0, (4, 2)))]
    for lab, y, col, ls_ in lines:
        bx.plot(b, y, color=col, lw=1.0, ls=ls_, label=lab, zorder=2)
    for key, lab, col, mk, fc, off in series[:2]:
        q = r[r.series == key]
        bx.plot(q.beta, np.maximum(np.abs(q.ratio - 1.0), 0.012), ls="none", marker=mk, ms=3.4, color=col, mfc=fc, mew=0.7,
                zorder=3)
    bx.set_xscale("log")
    bx.set_xlim(0.03, 0.65)
    bx.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5]))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    bx.xaxis.set_minor_formatter(NullFormatter())
    _logy(bx, 0.01, 8.0)
    bx.set_xlabel(r"Plug radius over pipe radius, $\beta$")
    bx.set_ylabel("Error of the yield stress")
    bx.legend(loc="lower left", title="Bound, 1% noise", title_fontsize=6.3, fontsize=6.3, handlelength=1.8, borderaxespad=0.3)
    ps.title(bx, "b", "Errors against the bound", dx=-34)
    ps.save(fig, OUT / "fig_yieldstress")
    r.to_csv(OUT / "fig_yieldstress_data.csv", index=False)
    NUM["yield_ratio_ranges"] = {f"{k}|{f}": [round(float(g.ratio.min()), 3), round(float(g.ratio.max()), 3)]
                                 for (k, f), g in r.groupby(["series", "fluid"])}


def fig_detection():
    """Failure detection without a rheometer: which mismatches the misfit check (and two simpler detectors) can see."""
    import matplotlib.pyplot as plt
    syn = pd.read_csv(ROOT / "results" / "detector_check" / "synthetic_scores.csv")
    summ = pd.read_csv(ROOT / "results" / "detector_check" / "synthetic_summary.csv")
    thr = json.loads((ROOT / "results" / "detector_check" / "thresholds.json").read_text())
    fig, axes = plt.subplots(2, 1, figsize=(ps.COL_W * 1.08, 4.55), gridspec_kw=dict(hspace=0.62, height_ratios=[1.25, 1]))
    rows = []
    ax = axes[0]
    style = [("in distribution", "0.6", "o", "as in training"), ("wall slip", C["vermillion"], "o", "wall slip"),
             ("Casson fluid", C["sky"], "s", "Casson fluid"), ("n outside range", C["black"], "^", "$n$ outside training range")]
    for key, col, mk, lab in style:
        d = syn[syn.scenario == key]
        z = d.misfit / thr["misfit"]
        ax.plot(z, d.err, ls="none", marker=mk, ms=1.7 if mk == "o" else 1.9, mew=0, color=col, alpha=0.55, label=lab,
                rasterized=True)
        rows += [dict(panel="a", scenario=key, misfit_over_alarm=a, err=b) for a, b in zip(z, d.err)]
    ax.axvline(1.0, color=C["black"], lw=0.7, ls="--")
    ax.axhline(0.10, color="0.5", lw=0.5, ls=":")
    ax.text(1.12, 0.97, r"flagged $\rightarrow$", transform=ax.get_xaxis_transform(), fontsize=6.5, color="0.25", va="top")
    ax.set_xscale("log")
    ax.set_xlim(0.03, 300)
    ax.xaxis.set_major_locator(FixedLocator([0.1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    _logy(ax, 5e-4, 1.5, ticks=(0.001, 0.01, 0.1, 1.0))
    ax.set_xlabel(r"Misfit of the predicted profile / alarm level, $\Delta/\Delta^*$")
    ax.set_ylabel(r"Flow-curve error $\epsilon_{\mathrm{fc}}$")
    leg = ax.legend(loc="lower right", markerscale=2.4, handletextpad=0.2, borderaxespad=0.2)
    for h in leg.legend_handles:
        h.set_alpha(1)
    ps.title(ax, "a", "The misfit separates slip from the rest")

    ax = axes[1]
    scen = [("wall slip", "Wall slip"), ("Casson fluid", "Casson fluid"), ("n outside range", "$n$ outside range")]
    dets = [("misfit", "misfit check", C["black"], C["black"]), ("wall", "wall velocity", "0.55", "0.55"),
            ("input", "input distance", "white", C["black"]), ("ensemble", "spread of copies", C["sky"], C["sky"])]
    w = 0.2
    for k, (det, lab, fc, ec) in enumerate(dets):
        vals = [float(summ[(summ.scenario == sc) & (summ.detector == det)].share_of_err_gt_10pct_flagged.iloc[0])
                for sc, _ in scen]
        xs = np.arange(len(scen)) + (k - 1.5) * w
        ax.bar(xs, vals, width=w, color=fc, edgecolor=ec, lw=0.6, label=lab)
        for x_, v_, (sc, _) in zip(xs, vals, scen):
            nb = int(summ[(summ.scenario == sc) & (summ.detector == det)].n_err_gt_10pct.iloc[0])
            if sc != "wall slip":                    # the counts behind the short bars
                ax.text(x_, v_ + 0.015, f"{int(round(v_ * nb))}", ha="center", va="bottom", fontsize=5.6, color="0.25")
        rows += [dict(panel="b", scenario=sc, detector=det, share_flagged=v) for (sc, _), v in zip(scen, vals)]
    nbig = [int(summ[(summ.scenario == sc) & (summ.detector == "misfit")].n_err_gt_10pct.iloc[0]) for sc, _ in scen]
    ax.set_xticks(np.arange(len(scen)))
    ax.set_xticklabels([f"{t}\n({nb} large errors)" for (_, t), nb in zip(scen, nbig)], fontsize=6.8)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", which="both", top=False, length=0)
    ax.set_ylim(0, 1.08)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylabel("Large errors flagged")
    ax.legend(loc="upper right", ncol=1, handlelength=1.0, handletextpad=0.3)
    ps.title(ax, "b", r"Share of the large errors ($\epsilon_{\mathrm{fc}} > 10\%$) flagged")
    NUM["fig5_detectors"] = summ.round(4).to_dict("records")
    NUM["fig5_thresholds"] = thr
    ps.save(fig, OUT / "fig_detection")
    pd.DataFrame(rows).to_csv(OUT / "fig_detection_data.csv", index=False)


# ----------------------------------------------------------------------------------------------------------------
def fig_accuracy():
    """With the same prior. (a, b) Distribution of the flow-curve error over the 500 test profiles for each estimator,
    without and with slip; (c) network error against the number of training simulations; (d) estimators on profiles
    inside and outside the training range."""
    import matplotlib.pyplot as plt
    G = ROOT / "results" / "generalization"
    bud = pd.read_csv(G / "budget_summary.csv")
    bud0 = pd.read_csv(G / "budget_lam0_summary.csv")
    bref = pd.read_csv(ROOT / "results" / "bayes_reference" / "summary.csv")
    per = pd.read_csv(ROOT / "results" / "bayes_reference" / "per_case.csv")
    wide = pd.read_csv(G / "wide_summary.csv")
    budpc = pd.read_csv(G / "budget_per_case.csv")
    widepc = pd.read_csv(G / "wide_per_case.csv")
    widepc = widepc[widepc.generator == "conf_noslip"]
    fig, axes = plt.subplots(2, 2, figsize=(ps.TEXT_W, 4.9), gridspec_kw=dict(wspace=0.3, hspace=0.52))
    rows = []
    # ---- (a, b) distributions
    est = [("LS, 3 starts", "Least\nsquares", C["blue"], ps.SOFT["blue"]),
           ("MAP-NLS, 3 starts", "MAP fit", C["orange"], ps.SOFT["orange"]),
           ("posterior mean, exact prior", "Exact\nBayes", C["purple"], ps.SOFT["purple"]),
           ("network (λ*)", "Network", C["green"], ps.SOFT["green"])]
    ROW_MED, ROW_TAIL = np.log10(1.9), np.log10(0.95)      # two rows of numbers above the distributions
    for ax, gen, letter, ttl in ((axes[0, 0], "conf_noslip", "a", "500 test profiles, no slip"),
                                 (axes[0, 1], "conf_slip", "b", "500 test profiles, with slip")):
        q = per[per.generator == gen]
        for k, (meth, lab, col, soft) in enumerate(est):
            e = q[q.method == meth].err_flowcurve_logrms.values
            assert len(e) == 500, meth
            le = np.log10(np.maximum(e, 1e-4))
            vp = ax.violinplot([le], positions=[k], widths=0.54, showextrema=False, points=200, bw_method=0.25)
            for body in vp["bodies"]:
                body.set_facecolor(soft)
                body.set_edgecolor(col)
                body.set_linewidth(0.9)
                body.set_alpha(1.0)
            top = np.sort(e)[-5:]                       # the five largest errors, as in the tails of a box plot
            ax.plot(np.full(5, k), np.log10(top), ls="none", marker="o", ms=2.0, color=col, mew=0, alpha=0.9)
            med = float(np.median(e))
            ax.plot([k - 0.15, k + 0.15], [np.log10(med)] * 2, color=col, lw=1.6, solid_capstyle="round", zorder=4)
            ax.plot(k, np.log10(med), "o", ms=4.2, mfc="white", mec=col, mew=1.3, zorder=5)
            ax.text(k, ROW_MED, f"{100 * med:.1f}%", ha="center", va="center", fontsize=6.8, color=col, fontweight="bold")
            ax.text(k, ROW_TAIL, f"{100 * np.mean(e > 0.1):.1f}%", ha="center", va="center", fontsize=6.8, color=col)
            rows.append(dict(panel=letter, generator=gen, method=meth, median=med, share_gt_10pct=float(np.mean(e > 0.1)),
                             rms=float(np.sqrt(np.mean(e ** 2)))))
        ax.axhline(np.log10(0.1), color="0.55", lw=0.7, ls=(0, (1, 2)), zorder=0)
        ax.text(-1.32, ROW_MED, "median", ha="left", va="center", fontsize=6.3, color="0.35")
        ax.text(-1.32, ROW_TAIL, "above 10%", ha="left", va="center", fontsize=6.3, color="0.35")
        ax.axhline(np.log10(0.62), color="0.8", lw=0.5, zorder=0)
        ax.set_xticks(range(len(est)))
        ax.set_xticklabels([e_[1] for e_ in est], fontsize=7.2)
        ax.tick_params(axis="x", length=0)
        ax.set_xlim(-1.4, len(est) - 0.45)
        ticks = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
        ax.set_yticks(np.log10(ticks))
        ax.set_yticklabels([ps.pct(t) for t in ticks])
        ax.set_ylim(np.log10(0.0006), np.log10(2.9))
        ax.set_ylabel(r"Flow-curve error $\epsilon_{\mathrm{fc}}$")
        ps.title(ax, letter, ttl)
    # ---- (c) simulation budget
    ax = axes[1, 0]
    for gen, ls, mfc, lab in (("conf_noslip", "-", C["green"], "no slip"), ("conf_slip", "--", "white", "slip")):
        b = bud[bud.generator == gen].sort_values("N")
        ax.plot(b.N, b["median"], color=C["green"], ls=ls, marker="^", ms=3.8, mfc=mfc, mew=0.9, lw=1.1,
                label=f"Network, {lab}")
        b0 = bud0[bud0.generator == gen].sort_values("N")
        ax.plot(b0.N, b0["median"], color=C["grey"], ls=ls, marker="s", ms=3.2,
                mfc=C["grey"] if ls == "-" else "white", mew=0.9, lw=1.0, label=f"No physics term, {lab}")
        NUM[f"fig6a_lam0_{gen}"] = dict(N=b0.N.tolist(), median=[round(float(v), 4) for v in b0["median"]],
                                        rms=[round(float(v), 4) for v in b0.rms],
                                        share_gt_10pct=[round(float(v), 4) for v in b0.share_gt_10pct])
        rows += [dict(panel="c", generator=gen, N=n_, median_no_physics=m_) for n_, m_ in zip(b0.N, b0["median"])]
        pm = float(bref[(bref.generator == gen) & (bref.method == "posterior mean, exact prior")]["median"].iloc[0])
        ax.axhline(pm, color=C["purple"], lw=1.0, ls=ls, zorder=0, label=f"Exact Bayes, {lab}")
        e_pm = per[(per.generator == gen) & (per.method == "posterior mean, exact prior")].err_flowcurve_logrms.values
        ax.axhspan(*_boot(e_pm), color=ps.SOFT["purple"], lw=0, zorder=-2, alpha=0.75)
        ci = np.array([_boot(budpc[(budpc.generator == gen) & (budpc.N == n_)].err.values) for n_ in b.N])
        ax.vlines(b.N, ci[:, 0], ci[:, 1], color=C["green"], lw=0.7, zorder=1)
        rows += [dict(panel="c", generator=gen, N=n_, median=m_, postmean_median=pm) for n_, m_ in zip(b.N, b["median"])]
        NUM[f"fig6a_{gen}"] = dict(N=b.N.tolist(), median=[round(float(v), 4) for v in b["median"]],
                                   rms=[round(float(v), 4) for v in b.rms],
                                   share_gt_10pct=[round(float(v), 4) for v in b.share_gt_10pct],
                                   dist_postmean=[round(float(v), 4) for v in b.median_dist_to_postmean],
                                   postmean_median=round(pm, 4))
    ax.axvline(2500, color="0.6", lw=0.6, ls=":")
    ax.text(2500 / 1.1, 0.985, "networks of\nthe other tests", transform=ax.get_xaxis_transform(), fontsize=6,
            color="0.35", va="top", ha="right", linespacing=1.0)
    ax.set_xscale("log")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_yticks([0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045])
    ax.set_ylim(0.0138, 0.0585)
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Training simulations")
    ax.set_ylabel(r"Median $\epsilon_{\mathrm{fc}}$")
    h_, l_ = ax.get_legend_handles_labels()
    order = [l_.index(f"{a_}, {b_}") for a_ in ("Network", "No physics term", "Exact Bayes") for b_ in ("no slip", "slip")]
    ax.legend([h_[i] for i in order], [l_[i] for i in order], loc="upper right", fontsize=6.3, handlelength=2.4,
              borderaxespad=0.3, labelspacing=0.3)
    ps.title(ax, "c", "More simulations, closer to exact Bayes")
    # ---- (d) inside and outside the training range
    ax = axes[1, 1]
    w = wide[wide.generator == "conf_noslip"]
    cats = [("original test set", "all", "Original\ntest set"), ("wide test set", "inside", "Wide set,\ninside"),
            ("wide test set", "scale outside", "Outside\nin scale"),
            ("wide test set", "shape outside", "Outside\nin shape")]
    series = [("Network, original prior", C["green"], "^", "white", "Network, original prior"),
              ("Network, wide prior, N = 20000", C["green"], "^", C["green"], "Network, wide prior"),
              ("MAP, original prior", C["orange"], "D", "white", "MAP, original prior"),
              ("MAP, wide prior", C["orange"], "D", C["orange"], "MAP, wide prior"),
              ("LS, 3 starts", C["blue"], "o", "white", "LS")]
    for k, (meth, col, mk, fc, lab) in enumerate(series):
        xs, ys = [], []
        for i, (ts, wh, _) in enumerate(cats):
            q = w[(w.test_set == ts) & (w.method == meth) & (w["where"] == wh)]
            if q.empty:
                continue
            xs.append(i + (k - 2) * 0.13)
            ys.append(float(q["median"].iloc[0]))
            sel = (widepc.test_set == ts) & (widepc.method == meth)
            e_ = widepc[sel if wh == "all" else sel & (widepc["where"] == wh)].err.values
            assert len(e_) == int(q.n.iloc[0]) and abs(np.median(e_) - ys[-1]) < 1e-9
            ax.vlines(xs[-1], *_boot(e_), color=col, lw=0.8, zorder=1)
            rows.append(dict(panel="d", method=meth, test_set=ts, where=wh, median=ys[-1], n=int(q.n.iloc[0])))
        ax.plot(xs, ys, ls="none", marker=mk, ms=5.0, color=col, mfc=fc, mew=1.1, label=lab)
    NUM["fig6b"] = [r for r in rows if r.get("panel") == "d"]
    NUM["fig6b_counts"] = {f"{ts}|{wh}": int(w[(w.test_set == ts) & (w["where"] == wh)].n.iloc[0]) for ts, wh, _ in cats}
    NUM["wide_summary"] = wide.round(4).to_dict("records")
    for xv in (0.5, 1.5, 2.5):
        ax.axvline(xv, color="0.85", lw=0.6, zorder=0)
    _logy(ax, 0.01, 0.1)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[2] for c in cats], fontsize=6.8)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", which="both", length=0)
    ax.set_xlim(-0.5, len(cats) - 0.5)
    ax.set_ylabel(r"Median $\epsilon_{\mathrm{fc}}$")
    ax.legend(loc="upper left", fontsize=6.3, ncol=1, handletextpad=0.2, borderaxespad=0.3)
    ps.title(ax, "d", "Out of range, network and MAP fit fail together")
    ps.save(fig, OUT / "fig_accuracy")
    pd.DataFrame(rows).to_csv(OUT / "fig_accuracy_data.csv", index=False)


def fig_duct():
    """Square duct (post hoc): (a) velocity field with unyielded regions; (b) accuracy against time per profile;
    (c) total cost against the number of profiles analysed."""
    import matplotlib.pyplot as plt
    from src.duct import SquareDuct
    D = ROOT / "results" / "duct"
    summ = pd.read_csv(D / "summary.csv")
    tim = pd.read_csv(D / "timing.csv").set_index("method")
    percase = pd.read_csv(D / "per_case.csv")
    gen = json.loads((D / "generation_log.json").read_text())
    emu_log = np.load(D / "emulator_N28.npz")
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT_W, 2.35), gridspec_kw=dict(wspace=0.42, width_ratios=[0.8, 1.1, 1.1]))
    rows = []
    # (a) field, B = 0.5, n = 0.5
    d = SquareDuct(56)
    F = d.field(d.solve(0.5, 0.5))
    full = np.block([[F[::-1, ::-1], F[::-1, 1:]], [F[1:, ::-1], F[1:, 1:]]])
    xg = np.linspace(-1, 1, full.shape[0])
    gx, gy = np.gradient(full, xg, xg)
    g = np.hypot(gx, gy)
    ax = axes[0]
    ax.contourf(xg, xg, full.T / full.max(), levels=np.linspace(0, 1, 11), cmap="Blues")
    ax.contourf(xg, xg, (g < 2e-3 * g.max()).T.astype(float), levels=[0.5, 1.5], colors=["0.35"], alpha=0.55)
    ax.plot([0, 1], [0, 0], color=C["vermillion"], lw=1.2)
    ax.plot(np.arange(8) / 7, np.zeros(8), "o", ms=2.6, mfc="white", mec=C["vermillion"], mew=0.8)
    ax.set_aspect("equal", adjustable="box", anchor="N")
    ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("$x/a$"); ax.set_ylabel("$y/a$")
    ps.title(ax, "a", "Square duct, $B = 0.5$")
    # (b) accuracy vs time
    ax = axes[1]
    sty = {"Network, N = 10000": (C["green"], "^", "Network"), "MAP, emulator": (C["orange"], "D", "MAP, table"),
           "LS, emulator": (C["blue"], "o", "LS, table"), "MAP, solver": (C["orange"], "s", "MAP, solver"),
           "LS, solver": (C["blue"], "s", "LS, solver"), "MAP, solver, network start": (C["purple"], "v",
                                                                                         "MAP, solver,\nnetwork start")}
    # Accuracy on all 500 test profiles. The fits that call the solver were run on the first 100 profiles, where they
    # return the same estimates as the fits with the tabulated model (to 1e-4), so they are drawn at those values.
    alltest = summ[summ.subset == "all test"].set_index("method")
    twin = {"MAP, solver": "MAP, emulator", "LS, solver": "LS, emulator", "MAP, solver, network start": "MAP, emulator"}
    sub = summ[summ.subset == "solver subset"].set_index("method")
    for k_, v_ in twin.items():
        assert abs(sub.loc[k_, "median"] - sub.loc[v_, "median"]) < 2e-4
    for meth, (col, mk, lab) in sty.items():
        q = alltest.loc[[twin.get(meth, meth)]]
        t, e = float(tim.loc[meth, "ms_per_profile"]), float(q["median"].iloc[0])
        e_all = percase[percase.method == twin.get(meth, meth)].err.values
        assert abs(np.median(e_all) - e) < 1e-9
        ax.vlines(t, *_boot(e_all), color=col, lw=0.8, zorder=1)
        ax.plot(t, e, marker=mk, ls="none", ms=5, color=col, mfc=col if "solver" in meth else "white", mew=1.0, label=lab)
        rows.append(dict(panel="b", method=meth, ms_per_profile=t, median_err=e, n=int(q.n.iloc[0])))
    NUM["duct_summary"] = summ.round(5).to_dict("records")
    NUM["duct_timing"] = tim.reset_index().round(4).to_dict("records")
    ax.set_xscale("log")
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Time per profile (ms)")
    ax.set_ylabel(r"Median $\epsilon_{\mathrm{fc}}$")
    ax.set_ylim(0, 0.05)
    ax.set_xlim(0.05, 1e5)
    ax.legend(loc="lower right", fontsize=5.8, ncol=2, handletextpad=0.2, columnspacing=0.6, borderaxespad=0.3)
    ps.title(ax, "b", "Same accuracy, very different cost")
    # (c) total cost vs number of profiles
    ax = axes[2]
    nprof = np.logspace(0, 6, 200)
    solve_s = float(np.median(emu_log["solve_s"]))
    net_off = (gen["train"]["n"] + gen["val"]["n"]) * solve_s + float(tim.loc["Network, N = 10000", "offline_train_s"])
    emu_off = emu_log["solve_s"].size * solve_s
    curves = [("Network", C["green"], "-", net_off, tim.loc["Network, N = 10000", "ms_per_profile"] / 1e3),
              ("MAP, emulator", C["orange"], "--", emu_off, tim.loc["MAP, emulator", "ms_per_profile"] / 1e3),
              ("MAP, solver", C["orange"], ":", 0.0, tim.loc["MAP, solver", "ms_per_profile"] / 1e3)]
    for lab, col, ls_, off, per in curves:
        tot = off + per * nprof
        ax.plot(nprof, tot / 3600, color=col, ls=ls_, lw=1.2, label=lab.replace("emulator", "table"))
        rows.append(dict(panel="c", method=lab, offline_s=off, s_per_profile=per))
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Profiles analysed")
    ax.set_ylabel("Total CPU time (h)")
    ax.legend(loc="upper left", fontsize=6)
    ps.title(ax, "c", "The network pays off late")
    per = {r["method"]: r["s_per_profile"] for r in rows if r.get("panel") == "c"}
    for n_be, off_ in ((net_off / (per["MAP, solver"] - per["Network"]), 0.0),
                       ((net_off - emu_off) / (per["MAP, emulator"] - per["Network"]), emu_off)):
        y_be = (net_off + per["Network"] * n_be) / 3600
        ax.plot(n_be, y_be, "o", ms=4.5, mfc="white", mec="0.2", mew=0.9, zorder=6)
        ax.annotate(f"{float(f'{n_be:.2g}'):,.0f}", xy=(n_be, y_be), xytext=(0, -11), textcoords="offset points",
                    ha="center", va="top", fontsize=6.0, color="0.2")
    NUM["fig8"] = dict(rows=rows, solve_s_median=solve_s, network_offline_s=net_off, emulator_offline_s=emu_off,
                       network_offline_h=net_off / 3600, emulator_offline_h=emu_off / 3600,
                       n_train_solves=int(gen["train"]["n"]), n_val_solves=int(gen["val"]["n"]),
                       break_even_vs_solver=net_off / (per["MAP, solver"] - per["Network"]),
                       break_even_vs_emulator=(net_off - emu_off) / (per["MAP, emulator"] - per["Network"]))
    ps.save(fig, OUT / "fig_duct")
    pd.DataFrame(rows).to_csv(OUT / "fig_duct_data.csv", index=False)


def fig_ductslip():
    """Square duct with power-law wall slip (four unknown shape parameters): (a) velocity field and the two measured
    lines; (b) accuracy against the number of simulations for the network and for a fit on a learned forward model;
    (c) total cost against the number of profiles analysed."""
    import matplotlib.pyplot as plt
    from src.duct import SquareDuct
    from src.duct_slip import SquareDuctSlip
    D = ROOT / "results" / "duct_slip"
    s = pd.read_csv(D / "summary.csv").set_index(["method", "subset"])
    tm = pd.read_csv(D / "timing.csv").set_index("method")
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT_W, 2.35), gridspec_kw=dict(wspace=0.45, width_ratios=[0.8, 1.1, 1.1]))
    rows = []
    # (a) field for B = 0.3, n = 0.5, phi = 1, q = 2 on the quarter cross-section
    Bq, nq, phi, q = 0.3, 0.5, 1.0, 2.0
    d0 = SquareDuct(42)
    uc0 = d0.field(d0.solve(Bq, nq))[0, 0]
    d = SquareDuctSlip(42)
    F = d.field(d.solve(Bq, nq, phi * uc0, q))
    g = np.linspace(0, 1, F.shape[0])
    ax = axes[0]
    ax.contourf(g, g, (F / F[0, 0]).T, levels=np.linspace(0, 1.0001, 11), cmap="Blues")
    x8 = np.arange(8) / 7
    ax.plot(x8, 0 * x8, "o-", color=C["vermillion"], ms=3.2, mfc="white", mew=0.9, lw=1.0, clip_on=False, zorder=5)
    ax.plot(x8, x8, "o-", color=C["vermillion"], ms=3.2, mfc="white", mew=0.9, lw=1.0, clip_on=False, zorder=5)
    ax.set_aspect("equal")
    ax.set_anchor("N")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1]), ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"$x/a$"), ax.set_ylabel(r"$y/a$")
    ps.title(ax, "a", "Duct with wall slip")
    NUM["ductslip_wall_over_centre"] = dict(midplane=round(float(F[-1, 0] / F[0, 0]), 3), corner=round(float(F[-1, -1] / F[0, 0]), 3))
    # (b) accuracy against the number of simulations
    ax = axes[1]
    Ns = [2500, 10000, 20000]
    for name, col, mk, lab, dx in (("Network, N = {}", C["green"], "^", "Network", 0.95),
                                   ("MAP, emulator, N = {}, 1 start", C["orange"], "D", "MAP fit, learned forward model", 1.05)):
        q_ = [s.loc[(name.format(n_), "all test")] for n_ in Ns]
        med = np.array([r["median"] for r in q_])
        lo, hi = np.array([r["median_lo"] for r in q_]), np.array([r["median_hi"] for r in q_])
        ax.errorbar(np.array(Ns) * dx, med, yerr=[med - lo, hi - med], color=col, marker=mk, ms=4.5, mfc="white", mew=1.0,
                    lw=1.0, elinewidth=0.8, capsize=0, label=lab)
        rows += [dict(panel="b", method=lab, N=n_, median=m_, lo=a_, hi=b_) for n_, m_, a_, b_ in zip(Ns, med, lo, hi)]
    r = s.loc[("MAP, solver, start at the box centre", "solver subset")]
    ax.axhspan(r["median_lo"], r["median_hi"], color=ps.SOFT["blue"], lw=0, zorder=0)
    ax.axhline(r["median"], color=C["blue"], lw=1.0, label="MAP fit, solver (40 profiles)")
    rows.append(dict(panel="b", method="MAP fit, solver", N=0, median=r["median"], lo=r["median_lo"], hi=r["median_hi"]))
    ax.set_xscale("log")
    ax.set_xticks(Ns)
    ax.set_xticklabels(["2,500", "10,000", "20,000"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlim(1900, 27000)
    ax.set_ylim(0.012, 0.047)
    ax.set_yticks([0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.045])
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=1))
    ax.set_xlabel("Training simulations")
    ax.set_ylabel(r"Median $\epsilon_{\mathrm{fc}}$")
    ax.legend(loc="upper right", fontsize=5.8, handletextpad=0.4, borderaxespad=0.3)
    ps.title(ax, "b", "The network needs more data")
    # (c) total cost in processor time, with the cold solve of the fit run as the unit
    ax = axes[2]
    cold = float(tm.loc["MAP, solver, start at the box centre", "ref_cold_solve_ms"]) / 1e3 / 3600      # hours
    nprof = np.logspace(0, 6, 200)
    curves = [("Network, N = 10000", "Network", C["green"], "-"),
              ("MAP, emulator, N = 2500, 1 start", "MAP fit, learned forward model", C["orange"], "--"),
              ("MAP, solver, start at the box centre", "MAP fit, solver", C["blue"], ":")]
    cost = {}
    for meth, lab, col, ls_ in curves:
        off, per = float(tm.loc[meth, "offline_total_cold_solves"]), float(tm.loc[meth, "cold_solves_per_profile"])
        cost[meth] = (off, per)
        ax.plot(nprof, (off + per * nprof) * cold, color=col, ls=ls_, lw=1.2, label=lab)
        rows.append(dict(panel="c", method=lab, offline_cold_solves=off, cold_solves_per_profile=per))
    for a_, b_ in (("Network, N = 10000", "MAP, solver, start at the box centre"),
                   ("Network, N = 10000", "MAP, emulator, N = 2500, 1 start")):
        n_be = (cost[a_][0] - cost[b_][0]) / (cost[b_][1] - cost[a_][1])
        y_be = (cost[a_][0] + cost[a_][1] * n_be) * cold
        ax.plot(n_be, y_be, "o", ms=4.5, mfc="white", mec="0.2", mew=0.9, zorder=6)
        ax.annotate(f"{float(f'{n_be:.2g}'):,.0f}", xy=(n_be, y_be), xytext=(0, -11), textcoords="offset points",
                    ha="center", va="top", fontsize=6.0, color="0.2")
    ax.set_xscale("log"), ax.set_yscale("log")
    ax.set_xlabel("Profiles analysed")
    ax.set_ylabel("Total CPU time (h)")
    ax.legend(loc="upper left", fontsize=5.8)
    ps.title(ax, "c", "The network pays off late")
    ps.save(fig, OUT / "fig_ductslip")
    pd.DataFrame(rows).to_csv(OUT / "fig_ductslip_data.csv", index=False)


def fig_calibration():
    """Calibration of the predicted parameter uncertainty on the synthetic test sets (appendix figure)."""
    import matplotlib.pyplot as plt
    from scipy.stats import norm
    per = pd.read_csv(ROOT / "results" / "uq" / "synthetic_per_case.csv")
    fig, ax = plt.subplots(figsize=(ps.COL_W * 0.78, ps.COL_W * 0.72))
    rows = []
    levels = np.linspace(0.05, 0.95, 19)
    for gen, ls_, lab0 in (("conf_noslip", "-", "no slip"), ("conf_slip", "--", "slip")):
        q = per[per.generator == gen]
        for col_, c_ in (("beta", C["blue"]), ("n", C["orange"]), ("kappa", C["green"])):
            cov = [float(np.mean(np.abs(q[f"z_{col_}"]) <= norm.ppf(0.5 + lv / 2))) for lv in levels]
            ax.plot(levels, cov, color=c_, ls=ls_, lw=1.0,
                    label={"beta": r"$\beta$", "n": "$n$", "kappa": r"$\kappa$"}[col_] if gen == "conf_noslip" else None)
            rows += [dict(generator=gen, param=col_, nominal=lv, observed=cv) for lv, cv in zip(levels, cov)]
    ax.plot([0, 1], [0, 1], color="0.6", lw=0.6)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_xlabel("Nominal coverage")
    ax.set_ylabel("Observed coverage")
    ax.legend(loc="upper left", fontsize=6.5, title="solid: no slip\ndashed: slip", title_fontsize=5.8)
    ps.save(fig, OUT / "fig_calibration")
    pd.DataFrame(rows).to_csv(OUT / "fig_calibration_data.csv", index=False)


def fig_pooling():
    """Several pressure gradients: (a) synthetic fluids with five profiles; (b) flow-curve error and (c) yield
    stress relative to the rheometer for the measured fluids with more than one profile."""
    import matplotlib.pyplot as plt
    M = ROOT / "results" / "multi_profile"
    syn = pd.read_csv(M / "synthetic_per_fluid.csv")
    ex = pd.read_csv(M / "experimental_by_fluid.csv")
    fig, axes = plt.subplots(1, 3, figsize=(ps.TEXT_W, 2.35), gridspec_kw=dict(wspace=0.36, width_ratios=[0.95, 1.2, 1.2]))
    rows = []
    ax = axes[0]
    meths = [("single_profile", "Single profile"), ("pooled_mean", "Pooled, mean"),
             ("pooled_weighted", "Pooled, weighted"), ("joint_ls", "Joint LS"), ("joint_map", "Joint MAP")]
    mcol = [C["green"], C["green"], C["green"], C["blue"], C["orange"]]
    for k, (gen, mk, lab) in enumerate((("conf_noslip", "o", "no slip"), ("conf_slip", "s", "slip"))):
        q = syn[syn.generator == gen]
        med = [float(q[m].median()) for m, _ in meths]
        for j, (v, col) in enumerate(zip(med, mcol)):
            ax.vlines(j + (k - 0.5) * 0.22, *_boot(q[meths[j][0]].values), color=col, lw=0.8, zorder=1)
            ax.plot(j + (k - 0.5) * 0.22, v, ls="none", marker=mk, ms=4.5, color=col, mfc=col if k == 0 else "white",
                    mew=1.0)
        ax.plot([], [], ls="none", marker=mk, ms=4.5, color="0.3", mfc="0.3" if k == 0 else "white", mew=1.0, label=lab)
        rows += [dict(panel="a", generator=gen, method=m, median=v) for (m, _), v in zip(meths, med)]
        rows += [dict(panel="a", generator=gen, method=m, median=float(q[m].median()))
                 for m in ("tau_y_rel_single", "tau_y_rel_pooled", "tau_y_rel_joint_ls", "tau_y_rel_joint_map")]
    _logy(ax, 0.001, 0.05)
    ax.set_xticks(range(len(meths)))
    ax.set_xticklabels([l for _, l in meths], fontsize=6.3, rotation=32, ha="right", rotation_mode="anchor")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="x", which="both", top=False, length=0)
    ax.set_xlim(-0.6, len(meths) - 0.4)
    ax.set_ylabel(r"Median $\epsilon_{\mathrm{fc}}$ per fluid")
    ax.legend(loc="lower left", fontsize=6.5)
    ax.text(0.97, 0.965, "simulated fluids,\n5 profiles each", transform=ax.transAxes, fontsize=6.0, color="0.3",
            ha="right", va="top", linespacing=1.0)
    ps.title(ax, "a", "Pooling pins the flow curve")
    q = ex[(ex.model == "slip") & (ex.inputs == "raw")].set_index("fluid")
    fl = ["F1", "F2", "F3", "P2", "C1", "C2", "C3"]
    series = (("single", "Single profile (network)", C["green"], "^", "white"),
              ("pooled", "Pooled network", C["green"], "^", C["green"]),
              ("joint", "Joint LS", C["blue"], "o", "white"))
    err_col = dict(single="single_profile_median", pooled="pooled_weighted", joint="joint_ls")
    ty_col = dict(single="single_tau_y_median", pooled="weighted_tau_y", joint="joint_tau_y")
    for ax, cols, panel in ((axes[1], err_col, "b"), (axes[2], ty_col, "c")):
        for k, (key, lab, col, mk, fc) in enumerate(series):
            xs = np.arange(len(fl)) + (k - 1) * 0.22
            ys = np.array([float(q.loc[f, cols[key]]) for f in fl])
            if panel == "c":
                ys = ys / np.array([float(q.loc[f, "tau_y_ref"]) for f in fl])
                shown = np.maximum(ys, 0.017)       # estimates that collapse to zero: marker with an arrow down
                ax.plot(xs, shown, ls="none", marker=mk, ms=4.5, color=col, mfc=fc, mew=1.0, label=lab, zorder=5)
                for x_, y_ in zip(xs, ys):
                    if y_ < 0.017:
                        ax.annotate("", xy=(x_, 0.0102), xytext=(x_, 0.0152),
                                    arrowprops=dict(arrowstyle="-|>", lw=0.8, color=col, mutation_scale=6, shrinkA=0,
                                                    shrinkB=0))
            else:
                ax.plot(xs, ys, ls="none", marker=mk, ms=4.5, color=col, mfc=fc, mew=1.0, label=lab)
            rows += [dict(panel=panel, fluid=f, method=key, value=float(y)) for f, y in zip(fl, ys)]
        ax.axvspan(4.5, 6.5, color="0.92", lw=0, zorder=0)
        ax.set_xticks(range(len(fl)))
        ax.set_xticklabels(fl)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.tick_params(axis="x", which="both", top=False, length=0)
        ax.set_xlim(-0.6, 6.6)
    ax = axes[1]
    ax.text(5.5, 0.0058, "reference\ninconsistent", ha="center", fontsize=5.8, color="0.35")
    _logy(ax, 0.005, 1.0)
    ax.set_ylabel(r"Median $\epsilon_{\mathrm{fc}}$ per fluid")
    ax.legend(loc="upper left", fontsize=6.0, handletextpad=0.2)
    ps.title(ax, "b", "Measured fluids: mixed gain")
    ax = axes[2]
    ax.axhline(1.0, color="0.3", lw=0.7, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(0.01, 3.0)
    ax.yaxis.set_major_locator(FixedLocator([0.01, 0.03, 0.1, 0.3, 1.0, 3.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_ylabel(r"Yield stress / rheometer yield stress")
    ps.title(ax, "c", "Joint fits can lose the yield stress")
    NUM["fig_pooling"] = rows
    NUM["pooling_measured"] = ex[(ex.model == "slip") & (ex.inputs == "raw")].round(4).to_dict("records")
    ps.save(fig, OUT / "fig_pooling")
    pd.DataFrame(rows).to_csv(OUT / "fig_pooling_data.csv", index=False)


TAB = ROOT / "paper" / "tables"


def table1():
    """Real data: fluids, rheometer laws, flow conditions (paper Table 1). Writes table1.csv and table1.tex (rows)."""
    from src.experimental_ingest import sample_at
    from src.ingest_peixinho import sample_with_wall
    from src.ingest_garciablanco import sample_sym
    re = pd.read_csv(ROOT / "results" / "real_lab2" / "reynolds_all_real_profiles.csv").set_index("profile")
    rows = []
    for lab, pf, idf, sampler in (("1", "hadjarab2024_profiles.csv", "hadjarab2024_profile_index.csv",
                                   lambda d: sample_at(d, np.arange(8) / 7)[0]),
                                  ("2", "peixinho2004_profiles.csv", "peixinho2004_profile_index.csv",
                                   lambda d: sample_with_wall(d, np.arange(8) / 7)[0]),
                                  ("3", "garciablanco2023_profiles.csv", "garciablanco2023_profile_index.csv",
                                   lambda d: sample_sym(d, np.arange(8) / 7)[0])):
        prof, idx = pd.read_csv(EXP / pf), pd.read_csv(EXP / idf)
        for f, g in idx.groupby("material_id", sort=True):
            ratio = [sampler(prof[prof.profile_id == p]) for p in g.profile_id]
            ratio = np.array([u[-1] / u[0] for u in ratio])
            r_ = g.set_index("profile_id").Re_MR if lab == "3" else re.loc[g.profile_id, "Re_MR"]
            rows.append(dict(lab=lab, fluid=f.replace("GB_", ""), profiles=len(g), tau_y=g.tau_y_ref.iloc[0], K=g.K_ref.iloc[0],
                             n=g.n_ref.iloc[0], tau_w_min=g.tau_w.min(), tau_w_max=g.tau_w.max(),
                             beta_min=(g.tau_y_ref / g.tau_w).min(), beta_max=(g.tau_y_ref / g.tau_w).max(),
                             Re_min=r_.min(), Re_max=r_.max(), wall_over_centre_min=ratio.min(),
                             wall_over_centre_max=ratio.max()))
    t = pd.DataFrame(rows)
    TAB.mkdir(parents=True, exist_ok=True)
    t.to_csv(TAB / "table1.csv", index=False)

    def rng_(a, b, fmt):
        return f"{a:{fmt}}" if f"{a:{fmt}}" == f"{b:{fmt}}" else f"{a:{fmt}}--{b:{fmt}}"

    def re_fmt(v):
        return f"{v:.2g}" if v < 10 else f"{v:.0f}"
    lines = []
    for r in t.itertuples():
        lines.append(f"{dict(zip('123', 'ABC'))[r.lab]} & {r.fluid} & {r.profiles} & {r.tau_y:g} & {r.K:g} & {r.n:g} & "
                     f"{rng_(r.tau_w_min, r.tau_w_max, '.3g')} & {rng_(r.beta_min, r.beta_max, '.2f')} & "
                     f"{re_fmt(r.Re_min) if re_fmt(r.Re_min) == re_fmt(r.Re_max) else re_fmt(r.Re_min) + '--' + re_fmt(r.Re_max)} & {rng_(r.wall_over_centre_min, r.wall_over_centre_max, '.2f')} \\\\")
    (TAB / "table1.tex").write_text("\n".join(lines) + "\n")
    NUM["table1"] = t.round(4).to_dict("records")


def table2():
    """Synthetic accuracy and cost per profile (m = 8, 1 % noise). Columns: standardized mean-squared error of the
    parameters (the quantity the posterior mean minimizes), RMS and median flow-curve error, share above 10 %, time."""
    hyb = pd.read_csv(ROOT / "results" / "hybrid" / "hybrid_synthetic.csv")
    mse = pd.read_csv(ROOT / "results" / "bayes_reference" / "param_mse.csv")
    rows = []
    for gen in ("conf_noslip", "conf_slip"):
        cost = json.loads((ROOT / "results" / gen / "compute_cost.json").read_text())
        pc = pd.read_csv(ROOT / "results" / gen / "per_case_predictions_test.csv")
        cond = pd.read_csv(ROOT / "data" / "synthetic" / gen / "conditions.csv")
        h = hyb[hyb.generator == gen]
        net_ms, bat_ms = cost["mlp_single_profile_ms"], cost["mlp_batched_ms_per_profile"]
        m1 = h[h.method == "MAP-NLS, 1 start (box centre)"]
        m3 = h[h.method == "MAP-NLS, 3 starts"]
        mw = h[h.method == "MAP-NLS, 1 start (network guess)"]
        assert np.allclose(m1.err_flowcurve_logrms.values, m3.err_flowcurve_logrms.values, atol=1e-5)
        ls = pc[(pc.method == "NLS (3-start)") & (pc.m == 8)]
        nw = h[h.method == "network (λ*)"]
        bay = pd.read_csv(ROOT / "results" / "bayes_reference" / "per_case.csv")
        bay = bay[bay.generator == gen]
        # the training prior's mean, used without any velocity data
        tr = cond[cond.split == "train"]
        te = cond[cond.split == "test"].set_index("condition_id").loc[nw.condition_id]
        mth = tr[["beta", "n", "kappa"]].mean().values
        ty0, K0, n0 = ph.physical_from_theta(mth[0], mth[1], mth[2], te.tau_w.values)
        from src.metrics import flow_curve_log_rms
        e0 = flow_curve_log_rms(ty0, K0, n0, te.tau_y.values, te.K.values, te.n.values, te.tau_w.values)
        sd_tr = tr[["beta", "n", "kappa"]].values.std(0)
        mse0 = float(np.mean(((mth - te[["beta", "n", "kappa"]].values) / sd_tr) ** 2))
        pm = bay[bay.method == "posterior mean, exact prior"]
        mq = mse[mse.generator == gen].set_index("estimator").param_mse
        entries = (("Prior mean, no velocity data", pd.DataFrame(dict(err_flowcurve_logrms=e0)), np.nan, mse0),
                   ("LS", ls, cost["nls_median_ms_per_profile"], mq["LS, 3 starts"]),
                   ("MAP, Gaussian prior", m3, m1.time_ms.median(), mq["MAP, Gaussian prior"]),
                   ("MAP, exact prior", bay[bay.method == "MAP, exact prior"], np.nan, mq["MAP, exact prior"]),
                   ("Posterior mean, exact prior", pm, np.nan, mq["Posterior mean, exact prior"]),
                   ("Posterior-mean flow curve$^a$", bay[bay.method == "posterior-mean flow curve"], np.nan, np.nan),
                   ("Network", nw, 3 * net_ms, mq["Network"]))
        for meth, d, t, pmse in entries:
            e = d.err_flowcurve_logrms
            assert len(e) == 500, meth
            rows.append(dict(generator=gen, method=meth, n=len(e), param_mse=float(pmse), median=float(e.median()),
                             rms=float(np.sqrt(np.mean(e ** 2))), share_gt_10pct=float((e > 0.1).mean()),
                             p95=float(e.quantile(0.95)), time_ms=float(t)))
        rows.append(dict(generator=gen, method="timing: MAP, three starts", time_ms=float(m3.time_ms.median())))
        rows.append(dict(generator=gen, method="timing: LS, three starts", time_ms=float(cost["nls_median_ms_per_profile"])))
        rows.append(dict(generator=gen, method="timing: MAP, one start at the network estimate",
                         time_ms=float(mw.time_ms.median() + 3 * net_ms)))
        rows.append(dict(generator=gen, method="timing: one network copy", time_ms=float(net_ms)))
        rows.append(dict(generator=gen, method="timing: network, batched, per profile", time_ms=float(bat_ms)))
        rows.append(dict(generator=gen, method="(one-off) data generation + 3 network trainings, s",
                         time_ms=1e3 * (cost["synthetic_generation_s"] + 3 * cost["mlp_train_s_lamstar"])))
        gr = pd.read_csv(ROOT / "results" / "expert" / "gradient_synthetic.csv")
        gr = gr[(gr.generator == gen) & (gr.m == 8) & (gr.method == "Gradient method")].iloc[0]
        rows.append(dict(generator=gen, method="Gradient method (appendix)", n=int(gr.n), median=float(gr["median"]),
                         share_gt_10pct=float(gr.share_gt_10pct), time_ms=float(gr.ms_per_profile), failed=int(gr.failed)))
        seeds = pc[(pc.method == "MLP (L_param + λ L_phys)") & (pc.m == 8)].groupby("seed").err_flowcurve_logrms.median()
        seeds0 = pc[(pc.method == "MLP (L_param)") & (pc.m == 8)].groupby("seed").err_flowcurve_logrms.median()
        NUM[f"single_copy_medians_{gen}"] = dict(physics=[round(float(v), 4) for v in seeds],
                                                 data_only=[round(float(v), 4) for v in seeds0])
    t = pd.DataFrame(rows)
    t.to_csv(TAB / "table2.csv", index=False)
    a, b = t[t.generator == "conf_noslip"].set_index("method"), t[t.generator == "conf_slip"].set_index("method")

    def tfmt(v):
        return f"{v:.2f}" if v < 1 else (f"{v:.0f}" if v >= 10 else f"{v:.1f}")

    def cell(x, y, f):
        return "--" if not (np.isfinite(x) and np.isfinite(y)) else f"{f(x)} / {f(y)}"
    lines = []
    for meth in a.index:
        if meth.startswith(("timing", "(one-off)", "Gradient")):
            continue
        ra, rb = a.loc[meth], b.loc[meth]
        tt = cell(ra.time_ms, rb.time_ms, tfmt)
        if meth.startswith("MAP, exact") or meth.startswith("Posterior"):
            tt = r"$\sim 10^3$" if meth.startswith("Posterior mean") else "--"
        shown = {"MAP, Gaussian prior": "MAP fit, Gaussian prior", "MAP, exact prior": "Posterior mode, exact prior"}.get(meth, meth)
        lines.append(f"{shown} & {cell(ra.param_mse, rb.param_mse, lambda v: f'{v:.2f}')} & "
                     f"{cell(100 * ra.rms, 100 * rb.rms, lambda v: f'{v:.1f}')} & "
                     f"{cell(100 * ra['median'], 100 * rb['median'], lambda v: f'{v:.1f}')} & "
                     f"{cell(100 * ra.share_gt_10pct, 100 * rb.share_gt_10pct, lambda v: f'{v:.1f}')} & {tt} \\\\")
    # the main text shows one Bayesian reference; the supplement has the table with all three
    extra = ("Posterior mode, exact prior", "Posterior-mean flow curve")
    (TAB / "table2_full.tex").write_text("\n".join(lines) + "\n")
    (TAB / "table2.tex").write_text("\n".join(l for l in lines if not l.startswith(extra)) + "\n")
    NUM["table2"] = t.round(5).to_dict("records")


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-going", action="store_true", help="report a figure whose results are missing and continue")
    a = ap.parse_args(argv)
    ps.apply()
    failed = []
    for f in (fig_overview, fig_problem, fig_bounds, fig_points_noise, fig_experiments, fig_flowcurves, fig_yieldstress,
              fig_ductslip,
              fig_detection, fig_accuracy, fig_duct, fig_pooling, fig_calibration, table1, table2):
        try:
            f()
            print("wrote", f.__name__)
        except Exception as e:  # noqa: BLE001
            if not a.keep_going:
                raise
            failed.append(f.__name__)
            print("FAILED", f.__name__, type(e).__name__, e)
    (OUT / "numbers.json").write_text(json.dumps(NUM, indent=1, default=float))
    if failed:
        print("not written:", ", ".join(failed))


if __name__ == "__main__":
    main()
