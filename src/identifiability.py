"""Identifiability: how well can sparse noisy velocities determine tau_y, n, K and the flow curve? (theory, no fitting)

python -m src.identifiability

Is the flow curve identifiable while the individual parameters are not? Here we compute the Cramer-Rao lower bound, i.e.
the smallest standard deviation ANY unbiased estimator can reach, from the exact model's Jacobian:
    Fisher information I = J^T J / sigma^2,  covariance >= I^{-1},  J = d(u_i/R)/d(beta, n, kappa)
for interior sensors x_i = (i+1)/(m+1) with noise sigma = 1 % of the bulk velocity U, or for the
paper's layout from the axis to the wall (crlb(..., layout="uniform", noise_ref="uc")), with tau_w known.
Because sigma scales with U, the bounds depend only on (beta, n, m, noise), not on the stress level.
Derived quantities by the delta method: tau_y relative sd = sd(beta)/beta; sd of ln K = sd(kappa);
flow-curve sd = RMS over two decades below the wall shear rate of sd(ln tau(gamma_dot)).
Outputs: results/identifiability/crlb.csv and crlb_figure.{pdf,png} with crlb_figure_data.csv.
"""
import numpy as np
import pandas as pd

from src import plot_style as ps
from src.config import ROOT
from src.models import bulk_v, v_noslip


def crlb(beta, n, m, noise=0.01, kappa=0.0, layout="interior", noise_ref="U"):
    """noise_ref: "U" (sigma = noise x bulk velocity) or "uc" (sigma = noise x centreline velocity, as in the paper)."""
    x = (np.arange(m) + 1) / (m + 1) if layout == "interior" else np.arange(m) / (m - 1)
    th = np.array([[beta, n, kappa]])
    _, J = v_noslip(x, th)
    J = J[0]
    sigma = noise * (bulk_v(th)[0] if noise_ref == "U" else v_noslip(np.zeros(1), th)[0][0, 0])
    I = J.T @ J / sigma ** 2
    if np.linalg.matrix_rank(J, tol=1e-10 * np.abs(J).max()) < 3:  # fewer than 3 informative sensors: not identifiable
        return dict(beta=beta, n=n, m=m, noise=noise, layout=layout, identifiable=False)
    cov = np.linalg.inv(I)
    sd = np.sqrt(np.diag(cov))
    corr = cov / np.outer(sd, sd)
    # flow curve tau/tau_w = beta + e^kappa * g^n over two decades below the wall shear rate (g in 1/s with R = 1)
    gw = ((1 - beta) / np.exp(kappa)) ** (1 / n)
    g = gw * 10.0 ** np.linspace(-2, 0, 50)
    t = beta + np.exp(kappa) * g ** n
    grad = np.stack([np.ones_like(g), np.exp(kappa) * g ** n * np.log(g), np.exp(kappa) * g ** n], axis=1) / t[:, None]
    var_log_tau = np.einsum("gi,ij,gj->g", grad, cov, grad)
    return dict(beta=beta, n=n, m=m, noise=noise, layout=layout, identifiable=True, sd_beta=sd[0], tau_y_rel_sd=sd[0] / beta, sd_n=sd[1],
                sd_lnK=sd[2], corr_n_kappa=corr[1, 2], corr_beta_n=corr[0, 1],
                flowcurve_sd=float(np.sqrt(np.mean(var_log_tau))), cond_fisher=float(np.linalg.cond(I)))


def worst_shift(beta, n, m, departure=0.01, sign=1.0):
    """Relative shift of the least-squares yield stress caused by a systematic departure from the model.

    The departure has root-mean-square size `departure` x centreline velocity and the shape to which the fitted plug
    radius is most sensitive, J (J^T J)^-1 e_beta. For the linearized fit the shift is sqrt(m) times the Cramer-Rao
    bound at noise `departure` (Cauchy-Schwarz), so it does not fall with m. Returns (linearized shift, shift of an
    actual refit of the noise-free profile with the departure added), both relative to the yield stress."""
    from scipy.optimize import least_squares
    x = np.arange(m) / (m - 1)
    th0 = np.array([beta, n, 0.0])
    u0, J = v_noslip(x, th0[None])
    u0, J = u0[0], J[0]
    uc = v_noslip(np.zeros(1), th0[None])[0][0, 0]
    C = np.linalg.inv(J.T @ J)
    d = J @ C[:, 0]
    d = sign * d / np.sqrt(np.mean(d ** 2)) * departure * uc
    lin = float(C[0] @ (J.T @ d)) / beta
    fit = least_squares(lambda th: v_noslip(x, th[None])[0][0] - (u0 + d), th0, bounds=([0.0, 0.05, -10.0], [0.99, 3.0, 10.0]),
                        xtol=1e-14, ftol=1e-14, gtol=1e-14)
    return lin, float(fit.x[0] - beta) / beta


def main():
    rows = [crlb(b, n, m) for b in np.linspace(0.05, 0.85, 33) for n in (0.4, 0.55, 0.7) for m in (6, 8, 12)]
    rows += [crlb(b, 0.55, 8, layout="uniform incl. wall") for b in np.linspace(0.05, 0.85, 33)]
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "identifiability"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "crlb.csv", index=False)

    ps.apply()
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.6))
    panels = [("tau_y_rel_sd", r"$\tau_y$ relative sd"), ("sd_n", "sd of $n$"), ("flowcurve_sd", "flow-curve sd (log)")]
    d = df[(df.n == 0.55) & (df.layout == "interior") & df.identifiable]
    for ax, (col, lab) in zip(axes, panels):
        for k, m in enumerate((6, 8, 12)):
            g = d[d.m == m].sort_values("beta")
            ax.plot(g.beta, g[col], color=ps.BLUE_RAMP_3[k], lw=1.8, label=f"m = {m}")
        ax.set_yscale("log")
        ax.set_xlabel(r"plug fraction $\beta=\tau_y/\tau_w$")
        ax.set_title(lab, loc="left")
    axes[0].legend(fontsize=7)
    fig.text(0.01, -0.1, "Cramér–Rao lower bounds (best possible unbiased estimator), interior sensors, noise 1 % of U, n = 0.55, "
             "known wall stress. Curves rise steeply and stop where fewer than 3 sensors remain outside the plug.\nOther n behave alike (results/identifiability/crlb.csv).", fontsize=6.5, color=ps.TEXT_2)
    fig.tight_layout()
    ps.save(fig, ROOT / "results" / "identifiability" / "crlb_figure")
    d.to_csv(ROOT / "results" / "identifiability" / "crlb_figure_data.csv", index=False)
    print("not identifiable (fewer than 3 sensors outside the plug):",
          df[~df.identifiable].groupby("m").beta.min().round(3).to_dict())
    s = df[(df.layout == "interior") & (df.m == 8) & df.identifiable].groupby("n").apply(lambda g: pd.Series({
        "tau_y_rel_sd at beta=0.05": g.iloc[0].tau_y_rel_sd, "tau_y_rel_sd at beta=0.85": g.iloc[-1].tau_y_rel_sd,
        "sd_n range": f"{g.sd_n.min():.3f}-{g.sd_n.max():.3f}", "flowcurve_sd max": g.flowcurve_sd.max(),
        "corr(n, ln K) range": f"{g.corr_n_kappa.min():.2f}-{g.corr_n_kappa.max():.2f}"}), include_groups=False)
    pd.set_option("display.width", 200)
    print(s.to_string())


if __name__ == "__main__":
    main()
