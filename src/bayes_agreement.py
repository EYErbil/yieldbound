"""How close is the network to the exact Bayesian answer, profile by profile? (post hoc)

python -m src.bayes_agreement        (after python -m src.bayes_reference)

Two analyses on the main synthetic test sets (m = 8, 1 % noise, 500 profiles each, no slip and slip):

1. Agreement with the posterior mean. For every test profile, the distance of each estimator (network, MAP with the
   Gaussian prior, LS) from the exact posterior mean of results/bayes_reference/posterior_theta.csv:
     z_k   = |theta_hat_k - E[theta_k | data]| / sd[theta_k | data]        (k = beta, n, kappa)
     d_fc  = RMS log difference between the estimator's flow curve and the posterior-mean flow curve, over the same
             two decades of shear rate as the flow-curve error (below the true wall shear rate).
   An estimator that approximates the posterior mean has z << 1 (it sits well inside the posterior) and d_fc small
   compared with the flow-curve error of the posterior mean itself.

2. Paired bootstrap confidence intervals (10 000 resamples of the 500 profiles) for the differences between the network
   and each other estimator in median error, RMS error and share of errors above 10 %, so that "more accurate" and
   "close to" in the paper are backed by intervals.

Outputs results/bayes_reference/{agreement_per_case,agreement_summary,paired_ci}.csv
"""
import numpy as np
import pandas as pd

from src.config import ROOT, derive_rng
from src.metrics import wall_shear_rate

OUT = ROOT / "results" / "bayes_reference"
N_BOOT = 10_000


def theta_hat(df, tau_w):
    """(beta, n, kappa) from physical estimates at the known wall shear stress."""
    return np.c_[df.tau_y_hat / tau_w, df.n_hat, np.log(df.K_hat / tau_w)]


def flow_curve_distance(th_a, th_b, true):
    """RMS log difference between the flow curves of theta_a and theta_b over [gw/100, gw], gw the TRUE wall shear rate."""
    tw = true.tau_w.values
    gw = wall_shear_rate(true.tau_y.values, true.K.values, true.n.values, tw)
    gd = gw[:, None] * 10.0 ** np.linspace(-2, 0, 50)[None, :]

    def tau(th):
        return (th[:, 0] * tw)[:, None] + (np.exp(th[:, 2]) * tw)[:, None] * gd ** th[:, 1][:, None]
    return np.sqrt(np.mean(np.log(tau(th_a) / tau(th_b)) ** 2, axis=1))


def load_estimates(gen):
    hyb = pd.read_csv(ROOT / "results" / "hybrid" / "hybrid_synthetic.csv")
    hyb = hyb[hyb.generator == gen]
    pc = pd.read_csv(ROOT / "results" / gen / "per_case_predictions_test.csv")
    pc = pc[(pc.method == "NLS (3-start)") & (pc.m == 8) & (pc.noise == 0.01)]
    est = {"Network": hyb[hyb.method == "network (λ*)"],
           "MAP, Gaussian prior": hyb[hyb.method == "MAP-NLS, 3 starts"],
           "LS, 3 starts": pc}
    return {k: v.set_index("condition_id") for k, v in est.items()}


def summary_stats(e):
    return np.array([np.median(e), np.sqrt(np.mean(e ** 2)), np.mean(e > 0.10)])


def main():
    post = pd.read_csv(OUT / "posterior_theta.csv")
    errs = pd.read_csv(OUT / "per_case.csv")
    rows, summ, ci = [], [], []
    for gen in ("conf_noslip", "conf_slip"):
        p = post[post.generator == gen].set_index("condition_id")
        est = load_estimates(gen)
        true = est["Network"].loc[p.index, ["tau_y", "K", "n", "tau_w"]]
        pm = p[["pm_beta", "pm_n", "pm_kappa"]].values
        sd = p[["sd_beta", "sd_n", "sd_kappa"]].values
        for name, d in est.items():
            th = theta_hat(d.loc[p.index], true.tau_w.values)
            z = np.abs(th - pm) / sd
            dfc = flow_curve_distance(th, pm, true)
            rows.append(pd.DataFrame(dict(generator=gen, condition_id=p.index, estimator=name, z_beta=z[:, 0],
                                          z_n=z[:, 1], z_kappa=z[:, 2], dist_flowcurve_to_postmean=dfc)))
            summ.append(dict(generator=gen, estimator=name, median_z_beta=np.median(z[:, 0]),
                             median_z_n=np.median(z[:, 1]), median_z_kappa=np.median(z[:, 2]),
                             share_all_z_below_0p5=float(np.mean((z < 0.5).all(axis=1))),
                             share_all_z_below_1=float(np.mean((z < 1.0).all(axis=1))),
                             median_dist_flowcurve_to_postmean=float(np.median(dfc)),
                             p90_dist_flowcurve_to_postmean=float(np.quantile(dfc, 0.9))))
        # paired bootstrap of error differences: network minus each other method, same profiles
        e = errs[errs.generator == gen].pivot(index="condition_id", columns="method", values="err_flowcurve_logrms")
        e = e.loc[p.index]
        net = e["network (λ*)"].values
        rng = derive_rng(20261026, "bayes_agreement_boot", gen)
        idx = rng.integers(0, len(net), size=(N_BOOT, len(net)))
        for other in ("posterior mean, exact prior", "posterior-mean flow curve", "MAP, exact prior", "MAP-NLS, 3 starts",
                      "LS, 3 starts"):
            o = e[other].values
            point = summary_stats(net) - summary_stats(o)
            boot = np.array([summary_stats(net[i]) - summary_stats(o[i]) for i in idx])
            lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
            for j, stat in enumerate(("median", "rms", "share_gt_10pct")):
                ci.append(dict(generator=gen, comparison=f"network minus {other}", statistic=stat,
                               difference=point[j], ci_lo=lo[j], ci_hi=hi[j]))
    # 3. The direct test of the theory. The posterior mean minimizes the mean-squared error of the parameters under the
    #    prior, so no estimator can have a smaller one. Standardized squared error of (beta, n, kappa), the loss the
    #    networks are trained on, for every estimator, with a paired bootstrap of the difference from the posterior mean.
    mse_rows = []
    for gen in ("conf_noslip", "conf_slip"):
        p = post[post.generator == gen].set_index("condition_id")
        est = load_estimates(gen)
        true = est["Network"].loc[p.index, ["tau_y", "K", "n", "tau_w"]]
        th_true = np.c_[true.tau_y / true.tau_w, true.n, np.log(true.K / true.tau_w)]
        cond = pd.read_csv(ROOT / "data" / "synthetic" / gen / "conditions.csv")
        sd_tr = cond[cond.split == "train"][["beta", "n", "kappa"]].values.std(0)
        ths = {k: theta_hat(d.loc[p.index], true.tau_w.values) for k, d in est.items()}
        ths["Posterior mean, exact prior"] = p[["pm_beta", "pm_n", "pm_kappa"]].values
        ths["MAP, exact prior"] = p[["mode_beta", "mode_n", "mode_kappa"]].values
        se = {k: np.mean(((v - th_true) / sd_tr) ** 2, axis=1) for k, v in ths.items()}
        ref = se["Posterior mean, exact prior"]
        rng = derive_rng(20261121, "param_mse_boot", gen)
        idx = rng.integers(0, len(ref), size=(N_BOOT, len(ref)))
        for k, v in se.items():
            d = np.array([v[i].mean() - ref[i].mean() for i in idx])
            r = np.array([v[i].mean() / ref[i].mean() for i in idx])
            mse_rows.append(dict(generator=gen, estimator=k, param_mse=float(v.mean()),
                                 minus_posterior_mean=float(v.mean() - ref.mean()), ci_lo=float(np.percentile(d, 2.5)),
                                 ci_hi=float(np.percentile(d, 97.5)), ratio_to_posterior_mean=float(v.mean() / ref.mean()),
                                 ratio_lo=float(np.percentile(r, 2.5)), ratio_hi=float(np.percentile(r, 97.5)),
                                 **{f"mse_{c}": float(np.mean(((ths[k][:, j] - th_true[:, j]) / sd_tr[j]) ** 2))
                                    for j, c in enumerate(("beta", "n", "kappa"))}))
    mse = pd.DataFrame(mse_rows)
    mse.to_csv(OUT / "param_mse.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "agreement_per_case.csv", index=False)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "agreement_summary.csv", index=False)
    ci = pd.DataFrame(ci)
    ci.to_csv(OUT / "paired_ci.csv", index=False)
    post_ess = post.groupby("generator").ess.describe(percentiles=[0.05, 0.5])
    pd.set_option("display.width", 200)
    print(post_ess.round(1).to_string())
    print(summ.round(3).to_string())
    print(mse.round(4).to_string())
    print(ci.assign(**{c: ci[c] * 100 for c in ("difference", "ci_lo", "ci_hi")}).round(2).to_string())


if __name__ == "__main__":
    main()
