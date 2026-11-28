"""The exact posterior by two independent routes: is the reference of the paper an artefact of our own sampler?

python -m src.posterior_check [--n 20] [--workers 2]      (needs emcee)

The posterior means that the networks are compared with come from the importance sampler of src.posterior, which is
ours. Its test compares it with a brute-force quadrature on one constructed case. Here the posteriors of the first n
test profiles of each generator (m = 8, 1 % noise) are computed again in two ways that share nothing with the sampler
but the two density functions (closed-form prior, generator's likelihood):

quadrature  The density on a grid of 260^3 points in the coordinates psi = (beta, n, ln centreline velocity), summed
            (no-slip generator only; the slip posterior has four dimensions). The grid covers the extent of the
            importance sample with a margin of half a standard deviation.
emcee       The ensemble Markov chain sampler of Foreman-Mackey et al. (2013) with its default stretch move, in the
            same coordinates: 64 walkers started from the prior draws with the highest likelihood, 4000 steps
            discarded, 20,000 kept. (Run in theta, where the posterior is a thin curved sheet, the same sampler
            under-samples the tails and returns standard deviations 4 to 14 % too small on the two profiles tried;
            quadrature settles which is right.)

For each route the tables give the difference between its posterior mean and that of the importance sampler in units
of the posterior standard deviation, and the ratio of the standard deviations.

Outputs: results/bayes_reference/independent_check.csv and independent_check_summary.csv (and the rows as they are
finished in independent_check_rows.jsonl, from which an interrupted run continues).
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
from src.config import ROOT, derive_rng, load_config  # noqa: E402
from src.data import load_observations  # noqa: E402
from src.models import theta_columns  # noqa: E402

OUT = ROOT / "results" / "bayes_reference"
NOISE = 0.01
N_WALKERS, N_BURN, N_KEEP = 64, 4000, 20_000
N_GRID = 260


def log_density_psi(cfg, x, v_obs, ps):
    """Log posterior density (unnormalized) in the coordinates psi; -inf outside the support."""
    th, logj, ok = po.from_psi(ps)
    out = np.full(len(ps), -np.inf)
    if ok.any():
        lp = po.log_prior(cfg, th[ok])
        out[ok] = lp + po.log_like(cfg, x, v_obs, th[ok], NOISE) + logj[ok]
    return np.where(np.isfinite(out), out, -np.inf), th, ok


def quadrature(cfg, x, v_obs, rng, n_grid=N_GRID):
    """Posterior mean and standard deviation of theta by summation on a grid in psi (three dimensions)."""
    s = po.sample_posterior(cfg, x, v_obs, NOISE, rng, return_samples=True)
    ps, w = po.to_psi(s["theta"]), s["weights"]
    sd = np.sqrt(w @ (ps - w @ ps) ** 2)
    g = [np.linspace(ps[:, k].min() - 0.5 * sd[k], ps[:, k].max() + 0.5 * sd[k], n_grid) for k in range(3)]
    tops, sums = [], []                                   # one slab of the grid at a time, each on its own scale
    for a in g[0]:
        P = np.stack(np.meshgrid([a], g[1], g[2], indexing="ij"), -1).reshape(-1, 3)
        lp, th, ok = log_density_psi(cfg, x, v_obs, P)
        if not ok.any() or not np.isfinite(lp.max()):
            continue
        th = np.where(ok[:, None], th, 0.0)
        wg = np.exp(lp - lp.max())
        tops.append(lp.max())
        sums.append(np.r_[wg.sum(), wg @ th, wg @ th ** 2])
    sc = np.exp(np.array(tops) - max(tops)) @ np.array(sums)
    mean = sc[1:4] / sc[0]
    return mean, np.sqrt(sc[4:7] / sc[0] - mean ** 2)


def _one(job):
    import emcee
    name, j = job
    cfg = load_config(f"configs/{name}.yaml")
    obs = load_observations(cfg, "test", 8, NOISE)
    c = obs.conds.iloc[j]
    v_obs = obs.u_noisy[j] / c.R
    names = theta_columns(cfg.get("model", "noslip"))
    d = len(names)
    rng = derive_rng(cfg["seed"], "independent_check", name, c.condition_id)
    np.random.seed(int(rng.integers(2 ** 31)))             # emcee draws from the global generator
    pool = po.prior_pool(cfg, 200_000, rng)
    p0 = po.to_psi(pool[np.argsort(po.log_like(cfg, obs.x, v_obs, pool, NOISE))[-N_WALKERS:]])
    sampler = emcee.EnsembleSampler(N_WALKERS, d, lambda ps: log_density_psi(cfg, obs.x, v_obs, ps)[0], vectorize=True)
    state = sampler.run_mcmc(p0, N_BURN)
    sampler.reset()
    sampler.run_mcmc(state, N_KEEP)
    tau = sampler.get_autocorr_time(quiet=True)
    th = po.from_psi(sampler.get_chain(flat=True))[0]
    row = dict(generator=name, condition_id=c.condition_id, acceptance=float(sampler.acceptance_fraction.mean()),
               tau_max=float(np.max(tau)), mc_z=float(np.sqrt(np.max(tau) / len(th))))
    row.update({f"emcee_mean_{nm}": th[:, k].mean() for k, nm in enumerate(names)})
    row.update({f"emcee_sd_{nm}": th[:, k].std() for k, nm in enumerate(names)})
    if d == 3:
        mean, sd = quadrature(cfg, obs.x, v_obs, rng)
        row.update({f"quad_mean_{nm}": mean[k] for k, nm in enumerate(names)})
        row.update({f"quad_sd_{nm}": sd[k] for k, nm in enumerate(names)})
    return row


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    jobs = [(g, j) for j in range(a.n) for g in ("conf_noslip", "conf_slip")]
    part = OUT / "independent_check_rows.jsonl"            # one line per finished profile; a new start continues
    rows = [json.loads(q) for q in part.read_text().splitlines() if q.strip().endswith("}")] if part.exists() else []
    have = {(r["generator"], r["job"]) for r in rows}
    todo = [q for q in jobs if q not in have]
    with ProcessPoolExecutor(a.workers) as ex, open(part, "a") as fh:
        for q, row in zip(todo, ex.map(_one, todo)):
            row = {k: (v.item() if hasattr(v, "item") else v) for k, v in row.items()} | {"job": q[1]}
            rows.append(row)
            fh.write(json.dumps(row) + "\n")
            fh.flush()
            print(q, "done", flush=True)
    d = pd.DataFrame([r for r in rows if r["job"] < a.n]).drop(columns="job")
    d = d.sort_values(["generator", "condition_id"]).merge(pd.read_csv(OUT / "posterior_theta.csv"),
                                                          on=["generator", "condition_id"])
    summ = []
    for g, q in d.groupby("generator"):
        names = theta_columns("slip" if g == "conf_slip" else "noslip")
        for route in ("emcee", "quad"):
            if f"{route}_mean_beta" not in q or q[f"{route}_mean_beta"].isna().all():
                continue
            z = np.abs(np.array([(q[f"{route}_mean_{k}"] - q[f"pm_{k}"]) / q[f"sd_{k}"] for k in names]))
            r = np.array([q[f"{route}_sd_{k}"] / q[f"sd_{k}"] for k in names])
            summ.append(dict(generator=g, route=route, profiles=len(q), median_z=float(np.median(z)),
                             max_z=float(z.max()), sd_ratio_min=float(r.min()), sd_ratio_median=float(np.median(r)),
                             sd_ratio_max=float(r.max()), median_mc_z=float(q.mc_z.median()),
                             max_tau=float(q.tau_max.max()), median_ess_importance=float(q.ess.median())))
    d.to_csv(OUT / "independent_check.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "independent_check_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
