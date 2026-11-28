"""How exact is the "exact" posterior? Numerical evidence for the reference of src.bayes_reference.

python -m src.posterior_convergence [--workers 2]

For the first N_PROF test profiles of each generator (m = 8, 1 % noise) the posterior is sampled twice more, each
time from an independent prior pool and with independent random numbers, and compared with the stored reference
(results/bayes_reference/posterior_theta.csv). For the no-slip model, where theta has three components, the first
N_QUAD profiles are also integrated on a brute-force grid of 121^3 points in the principal axes of the posterior. Differences of posterior means are
expressed in units of the posterior standard deviation of the same parameter.

Outputs: results/bayes_reference/convergence.csv and convergence_summary.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import posterior as po  # noqa: E402
from src.config import ROOT, load_config  # noqa: E402
from src.data import load_observations  # noqa: E402

OUT = ROOT / "results" / "bayes_reference"
N_PROF, N_QUAD, NOISE = 30, 10, 0.01
NAMES = {"conf_noslip": ["beta", "n", "kappa"], "conf_slip": ["beta", "n", "kappa", "phi"]}


def _quadrature(cfg, x, v_obs, mean, cov):
    """Tensor grid of 121^3 points in the principal axes of the posterior (+-8 standard deviations each). The
    posteriors are narrow ridges in (n, kappa), which a grid aligned with the parameter axes does not resolve; the
    sampler's covariance is used only to orient the grid."""
    z = np.linspace(-8.0, 8.0, 121)
    Z = np.stack(np.meshgrid(z, z, z, indexing="ij"), -1).reshape(-1, 3)
    th = mean + Z @ np.linalg.cholesky(cov).T
    lp = po.log_prior(cfg, th)
    keep = np.isfinite(lp)
    logp = np.full(len(th), -np.inf)
    logp[keep] = lp[keep] + po.log_like(cfg, x, v_obs, th[keep], NOISE)
    w = np.exp(logp - logp.max())
    w /= w.sum()
    m = w @ th
    return m, np.sqrt(w @ (th - m) ** 2)


def _task(job):
    name, j = job
    cfg = load_config(f"configs/{name}.yaml")
    obs = load_observations(cfg, "test", 8, NOISE)
    c = obs.conds.iloc[j]
    v = obs.u_noisy[j] / c.R
    runs = [po.sample_posterior(cfg, obs.x, v, NOISE, np.random.default_rng([20261122, k, j])) for k in (1, 2)]
    out = dict(generator=name, condition_id=c.condition_id, ess_1=runs[0]["ess"], ess_2=runs[1]["ess"])
    for k, p in enumerate(NAMES[name]):
        out[f"mean1_{p}"], out[f"mean2_{p}"], out[f"sd1_{p}"], out[f"sd2_{p}"] = (
            runs[0]["mean"][k], runs[1]["mean"][k], runs[0]["sd"][k], runs[1]["sd"][k])
    if name == "conf_noslip" and j < N_QUAD:
        m, s = _quadrature(cfg, obs.x, v, runs[0]["mean"], runs[0]["cov"])
        for k, p in enumerate(NAMES[name]):
            out[f"quad_mean_{p}"], out[f"quad_sd_{p}"] = m[k], s[k]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    jobs = [(g, j) for g in NAMES for j in range(N_PROF)]
    with ProcessPoolExecutor(a.workers) as ex:
        d = pd.DataFrame(list(ex.map(_task, jobs)))
    ref = pd.read_csv(OUT / "posterior_theta.csv").set_index("condition_id")
    summ = {}
    for g, names in NAMES.items():
        q = d[d.generator == g]
        r = ref.loc[q.condition_id]
        rep = np.array([np.abs(q[f"mean1_{p}"].values - q[f"mean2_{p}"].values) / q[f"sd1_{p}"].values for p in names])
        names_ref = [p for p in names if f"pm_{p}" in r.columns]
        sto = np.array([np.abs(q[f"mean1_{p}"].values - r[f"pm_{p}"].values) / q[f"sd1_{p}"].values for p in names_ref])
        sdr = np.array([q[f"sd1_{p}"].values / q[f"sd2_{p}"].values for p in names])
        summ[g] = dict(n_profiles=len(q), ess_min=float(min(q.ess_1.min(), q.ess_2.min())),
                       repeat_max_dmean_over_sd=float(rep.max()), repeat_median_dmean_over_sd=float(np.median(rep)),
                       stored_max_dmean_over_sd=float(sto.max()), repeat_max_sd_ratio_dev=float(np.abs(sdr - 1).max()))
        if g == "conf_noslip":
            k = q[q.quad_mean_beta.notna()]
            qd = np.array([np.abs(k[f"mean1_{p}"].values - k[f"quad_mean_{p}"].values) / k[f"quad_sd_{p}"].values for p in names])
            qs = np.array([k[f"sd1_{p}"].values / k[f"quad_sd_{p}"].values for p in names])
            summ[g].update(n_quadrature=len(k), quad_max_dmean_over_sd=float(qd.max()),
                           quad_max_sd_ratio_dev=float(np.abs(qs - 1).max()))
    d.to_csv(OUT / "convergence.csv", index=False)
    json.dump(summ, open(OUT / "convergence_summary.json", "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
