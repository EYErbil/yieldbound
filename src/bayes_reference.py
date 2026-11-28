"""Bayesian references under the exact training distribution.

python -m src.bayes_reference [--workers 8]

The MAP fit of src.eval_map uses a Gaussian approximation of the networks' training distribution. The distribution
itself is not Gaussian: uniform and log-uniform draws of (tau_y, K, n, beta), kept only if the flow is laminar and
measurable. In the inference coordinates its density has a closed form (src.posterior.log_prior), so the posterior
of every test profile can be computed without approximation. For the main synthetic test sets (m = 8, 1 % noise,
with and without slip) this script computes, per profile,

  posterior mean       E[theta | data]. A network trained with a squared loss on theta approximates this quantity.
  posterior mode       the MAP estimate under the exact prior.
  posterior-mean flow curve   E[ln tau(shear rate) | data] on the scoring range of the profile. It is the best possible
                       estimate of the flow curve in the mean-square sense, and is not restricted to a
                       Herschel-Bulkley law.

by adaptive importance sampling (src.posterior.sample_posterior), and compares them with the network, the MAP fit
with the Gaussian prior and least squares on the same 500 test profiles.

Outputs in results/bayes_reference/: per_case.csv, summary.csv, ess.csv, ess_summary.json and posterior_theta.csv
(posterior mean, standard deviation and mode of theta per test profile).
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import physics as ph
from src import posterior as po
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.metrics import flow_curve_log_rms, wall_shear_rate
from src.models import get_spec, theta_columns

OUT = ROOT / "results" / "bayes_reference"
GENERATORS = ("conf_noslip", "conf_slip")
_W = {}


def draw_prior(cfg, n_target, rng):
    """theta draws (always four columns) and the clean centreline velocity / R, from the generator's priors and filters."""
    th = po.prior_pool(cfg, n_target, rng)
    b, n, k = th[:, 0], th[:, 1], th[:, 2]
    f = th[:, 3] if th.shape[1] > 3 else np.zeros(len(th))
    vc = n / (n + 1.0) * np.exp(-k / n) * (1.0 - b) ** (1.0 + 1.0 / n) * (1.0 + f)
    return np.c_[b, n, k, f], vc


def _init(name):
    cfg = load_config(f"configs/{name}.yaml")
    obs = load_observations(cfg, "test", 8, cfg["noise"]["levels"][0])
    pool = po.prior_pool(cfg, po.N_POOL, derive_rng(cfg["seed"], "posterior_pool", name))
    _W.update(cfg=cfg, obs=obs, pool=pool, pool_v=get_spec(cfg.get("model", "noslip"))["fn"](obs.x, pool)[0])


def flow_curve_mean_error(th, w, c):
    """Error of the posterior-mean flow curve E[ln tau | data] on the scoring range of the true parameters."""
    gw = wall_shear_rate(c.tau_y, c.K, c.n, c.tau_w)
    gd = float(gw) * 10.0 ** np.linspace(-2.0, 0.0, 50)
    lt = np.log(th[:, 0:1] * c.tau_w + np.exp(th[:, 2:3]) * c.tau_w * gd[None, :] ** th[:, 1:2])
    est = w @ lt
    ref = np.log(c.tau_y + c.K * gd ** c.n)
    return float(np.sqrt(np.mean((est - ref) ** 2)))


def _one(j):
    cfg, obs = _W["cfg"], _W["obs"]
    c = obs.conds.iloc[j]
    s = cfg["noise"]["levels"][0]
    rng = derive_rng(cfg["seed"], "posterior", cfg["name"], c.condition_id)
    r = po.sample_posterior(cfg, obs.x, obs.u_noisy[j] / c.R, s, rng, _W["pool"], _W["pool_v"], return_samples=True)
    names = theta_columns(cfg.get("model", "noslip"))
    row = dict(generator=cfg["name"], condition_id=c.condition_id, ess=r["ess"], n_drawn=r["n_drawn"],
               **{f"pm_{k}": v for k, v in zip(names, r["mean"])},
               **{f"sd_{k}": v for k, v in zip(names, r["sd"])},
               **{f"mode_{k}": v for k, v in zip(names, r["mode"])})
    errs = {}
    for meth, t in (("posterior mean, exact prior", r["mean"]), ("MAP, exact prior", r["mode"])):
        ty, K, n = ph.physical_from_theta(t[0], t[1], t[2], c.tau_w)
        errs[meth] = float(flow_curve_log_rms(ty, K, n, c.tau_y, c.K, c.n, c.tau_w)[0])
    errs["posterior-mean flow curve"] = flow_curve_mean_error(r["theta"], r["weights"], c)
    return row, errs, float(c.beta)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    rows, post_rows = [], []
    for name in GENERATORS:
        n_prof = len(load_observations(load_config(f"configs/{name}.yaml"), "test", 8, 0.01).conds)
        with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(name,)) as ex:
            res = list(ex.map(_one, range(n_prof), chunksize=5))
        for row, errs, beta in res:
            post_rows.append(row)
            for meth, e in errs.items():
                rows.append(dict(generator=name, condition_id=row["condition_id"], beta=beta, method=meth,
                                 err_flowcurve_logrms=e, ess=row["ess"] if meth.startswith("posterior mean") else np.nan))
        print(f"{name}: {n_prof} posteriors, effective sample size min {min(r[0]['ess'] for r in res):.0f}", flush=True)
    per = pd.DataFrame(rows)
    post = pd.DataFrame(post_rows)
    # the other estimators on the same profiles
    hyb = pd.read_csv(ROOT / "results" / "hybrid" / "hybrid_synthetic.csv")
    hyb = hyb[hyb.method.isin(["network (λ*)", "MAP-NLS, 3 starts"])][["generator", "condition_id", "method",
                                                                       "err_flowcurve_logrms"]]
    ls = []
    for name in GENERATORS:
        pc = pd.read_csv(ROOT / "results" / name / "per_case_predictions_test.csv")
        pc = pc[(pc.method == "NLS (3-start)") & (pc.m == 8)][["condition_id", "err_flowcurve_logrms"]]
        ls.append(pc.assign(generator=name, method="LS, 3 starts"))
    beta = per.drop_duplicates("condition_id").set_index("condition_id").beta
    other = pd.concat([hyb] + ls, ignore_index=True)
    other["beta"] = beta.loc[other.condition_id].values
    per = pd.concat([per, other], ignore_index=True)
    per.to_csv(OUT / "per_case.csv", index=False)
    post[["generator", "condition_id", "ess"]].assign(beta=beta.loc[post.condition_id].values).to_csv(OUT / "ess.csv",
                                                                                                    index=False)
    post.to_csv(OUT / "posterior_theta.csv", index=False)

    def summ(g):
        e = g.err_flowcurve_logrms
        sm = g.beta < 0.15
        return pd.Series(dict(median=e.median(), rms=np.sqrt(np.mean(e ** 2)), share_gt_10pct=(e > 0.1).mean(),
                              p95=e.quantile(0.95), median_beta_lt_015=e[sm].median(), n=len(e)))
    summary = per.groupby(["generator", "method"]).apply(summ, include_groups=False).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    json.dump({g: dict(median=float(v.ess.median()), p05=float(v.ess.quantile(0.05)), min=float(v.ess.min()))
               for g, v in post.groupby("generator")}, open(OUT / "ess_summary.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(summary.round(4).to_string())
    print(json.load(open(OUT / "ess_summary.json")))


if __name__ == "__main__":
    main()
