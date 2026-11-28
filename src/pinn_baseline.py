"""A physics-informed network (PINN) on the pipe profiles: a third kind of estimator, or a fit?

python -m src.pinn_baseline sweep [--workers 4]   # weight of the physics residual, on validation profiles
python -m src.pinn_baseline run   [--workers 4]   # 100 test profiles (no slip, m = 8, 1 % noise)

A PINN is trained on one measured profile at a time. A small network N(x) represents the velocity, the rheological
parameters theta = (beta, n, kappa) are trained with its weights, and the loss adds the misfit to the measured
velocities to the residual of the flow equation at collocation points. Here the momentum balance is integrated once
(tau = tau_w x in a pipe), so the residual is first order and needs no regularization of the yield criterion,

    v(x) = U (1 - x) N(x)                       (v = u / R; the factor 1 - x imposes no slip exactly)
    r(x) = dv/dx + exp(-kappa / n) max(x - beta, 0)^(1/n),

which is the formulation most favourable to the PINN. The loss is minimized with a trust-region least-squares method
and an analytic Jacobian, from three starts, as for the fits of the paper.

Two variants are run on the profiles of Table 2: the PINN as described, and the PINN with the Gaussian prior of the
MAP fit added to its loss. They are compared with least squares and with the MAP fit on the same profiles.

Outputs: results/pinn/lambda_sweep.csv, per_case.csv, summary.csv.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

from src.bayes_agreement import flow_curve_distance  # noqa: E402
from src.config import ROOT, derive_rng, load_config  # noqa: E402
from src.data import load_observations  # noqa: E402
from src.fit_nls import box_arrays, fit_profile  # noqa: E402
from src.generalization import flow_err, summarize  # noqa: E402

OUT = ROOT / "results" / "pinn"
CFG = "configs/conf_noslip.yaml"
H = 10                      # two hidden layers of H tanh units (141 weights, fewer than the collocation points)
N_COLL = 256                # collocation points
NOISE = 0.01
N_STARTS = 3
N_TEST = 100
N_VAL = 24
LAMBDAS = (1.0, 10.0, 100.0, 1000.0)
NW = 3 * H + H * H + H + 1  # weights of the network


def unpack(w):
    i = 0
    W1 = w[i:i + H]; i += H
    b1 = w[i:i + H]; i += H
    W2 = w[i:i + H * H].reshape(H, H); i += H * H
    b2 = w[i:i + H]; i += H
    W3 = w[i:i + H]; i += H
    return W1, b1, W2, b2, W3, w[i]


def net(x, w, jac=True):
    """N(x), dN/dx and, if jac, their derivatives with respect to the weights (columns ordered as in unpack)."""
    W1, b1, W2, b2, W3, b3 = unpack(w)
    h1 = np.tanh(x[:, None] * W1[None, :] + b1)
    d1 = 1.0 - h1 ** 2
    h2 = np.tanh(h1 @ W2.T + b2)
    d2 = 1.0 - h2 ** 2
    N = h2 @ W3 + b3
    q = (d1 * W1) @ W2.T
    dN = (d2 * q) @ W3
    if not jac:
        return N, dN, None, None
    P = len(x)
    g2 = d2 * W3                         # dN / dz2
    g2W2 = g2 @ W2
    g1 = g2W2 * d1                       # dN / dz1
    JN = np.concatenate([g1 * x[:, None], g1, (g2[:, :, None] * h1[:, None, :]).reshape(P, H * H), g2, h2,
                         np.ones((P, 1))], axis=1)
    a = W3 * (-2.0 * h2 * d2) * q        # d(dN/dx) / dz2 at fixed q
    c = (a @ W2) * d1 + g2W2 * W1 * (-2.0 * h1 * d1)      # d(dN/dx) / dz1
    JdN = np.concatenate([c * x[:, None] + g2W2 * d1, c,
                          (a[:, :, None] * h1[:, None, :] + g2[:, :, None] * (d1 * W1)[:, None, :]).reshape(P, H * H),
                          a, d2 * q, np.zeros((P, 1))], axis=1)
    return N, dN, JN, JdN


def source(x, th):
    """G(x; theta) = exp(-kappa / n) max(x - beta, 0)^(1/n) and its derivatives with respect to (beta, n, kappa)."""
    beta, n, kappa = th
    s = np.maximum(x - beta, 0.0)
    on = s > 0
    sc = np.where(on, np.maximum(s, 1e-12), 1.0)
    E = np.exp(-kappa / n)
    G = np.where(on, E * sc ** (1.0 / n), 0.0)
    dG = np.zeros((len(x), 3))
    dG[:, 0] = np.where(on, -E / n * sc ** (1.0 / n - 1.0), 0.0)
    dG[:, 1] = np.where(on, G * (kappa - np.log(sc)) / n ** 2, 0.0)
    dG[:, 2] = -G / n
    return G, dG


def residuals(p, xd, vt, xc, U, lam, prior, jac=True):
    """Residual vector (data, physics, prior) and its Jacobian. vt = measured v / U; prior = (mu, sd) or None."""
    w, th = p[:NW], p[NW:]
    wp = np.sqrt(lam * len(xd) / len(xc))
    Nd, _, JNd, _ = net(xd, w, jac)
    Nc, dNc, JNc, JdNc = net(xc, w, jac)
    G, dG = source(xc, th)
    r = [((1.0 - xd) * Nd - vt) / NOISE, wp * (-Nc + (1.0 - xc) * dNc + G / U) / NOISE]
    if prior is not None:
        r.append((th - prior[0]) / prior[1])
    r = np.concatenate(r)
    if not jac:
        return r, None
    J = np.zeros((len(r), len(p)))
    m, k = len(xd), len(xc)
    J[:m, :NW] = (1.0 - xd)[:, None] * JNd / NOISE
    J[m:m + k, :NW] = wp * (-JNc + (1.0 - xc)[:, None] * JdNc) / NOISE
    J[m:m + k, NW:] = wp * dG / U / NOISE
    if prior is not None:
        J[m + k:, NW:] = np.diag(1.0 / prior[1])
    return r, J


def fit_pinn(x, u_obs, R, lo, hi, lam, rng, prior=None, max_nfev=600):
    """Train the PINN on one profile from N_STARTS starts; returns theta, the data misfit, the physics residual and
    the number of residual evaluations."""
    v = np.asarray(u_obs, float) / R
    U = max(np.max(np.abs(v)), 1e-300)
    xc = (np.arange(N_COLL) + 0.5) / N_COLL
    lb = np.r_[np.full(NW, -np.inf), lo + 1e-9]
    ub = np.r_[np.full(NW, np.inf), hi - 1e-9]
    best, nfev = None, 0
    for s in range(N_STARTS):
        th0 = 0.5 * (lo + hi) if s == 0 else rng.uniform(lo, hi)
        w0 = np.r_[rng.normal(0, 3.0, H), rng.normal(0, 2.0, H), rng.normal(0, 1.0 / np.sqrt(H), H * H),
                   rng.normal(0, 0.5, H), rng.normal(0, 1.0 / np.sqrt(H), H), 0.5]
        sol = least_squares(lambda p: residuals(p, x, v / U, xc, U, lam, prior, jac=False)[0], np.r_[w0, th0],
                            jac=lambda p: residuals(p, x, v / U, xc, U, lam, prior)[1], bounds=(lb, ub), method="trf",
                            x_scale="jac", max_nfev=max_nfev)
        nfev += sol.nfev
        if best is None or sol.cost < best.cost:
            best = sol
    r = best.fun
    m = len(x)
    return dict(theta=best.x[NW:], cost=float(best.cost), data_rms=float(np.sqrt(np.mean((r[:m] * NOISE) ** 2))),
                phys_rms=float(np.sqrt(np.mean((r[m:m + N_COLL] * NOISE) ** 2) / max(lam * m / N_COLL, 1e-300))), nfev=nfev)


def _prior(cfg):
    cond = pd.read_csv(ROOT / "data" / "synthetic" / cfg["name"] / "conditions.csv")
    th = cond[cond.split == "train"][["beta", "n", "kappa"]].values
    return th.mean(0), th.std(0)


def _task(job):
    split, i, lam, with_prior = job[:4]
    max_nfev = job[4] if len(job) > 4 else 600
    cfg = load_config(CFG)
    obs = load_observations(cfg, split, 8, NOISE)
    lo, hi = box_arrays(cfg["theta_box"], "noslip")
    mu, sd = _prior(cfg)
    c = obs.conds.iloc[i]
    rng = derive_rng(cfg["seed"], "pinn", split, i, lam, int(with_prior))
    t0 = time.perf_counter()
    f = fit_pinn(obs.x, obs.u_noisy[i], c.R, lo, hi, lam, rng, prior=(mu, sd) if with_prior else None, max_nfev=max_nfev)
    t_pinn = time.perf_counter() - t0
    t0 = time.perf_counter()
    ref = fit_profile(obs.x, obs.u_noisy[i], c.R, lo, hi, n_starts=3, rng=derive_rng(cfg["seed"], "pinn_ref", split, i),
                      prior=dict(mu=mu, sd=sd, noise_rel=NOISE) if with_prior else None)
    t_ref = time.perf_counter() - t0
    return dict(split=split, i=i, condition_id=c.condition_id, lam=lam, prior=with_prior, theta=f["theta"],
                theta_ref=np.asarray(ref["theta"], float)[:3], data_rms=f["data_rms"], phys_rms=f["phys_rms"],
                nfev=f["nfev"], t_pinn=t_pinn, t_ref=t_ref)


def _table(res, split):
    cfg = load_config(CFG)
    obs = load_observations(cfg, split, 8, NOISE)
    rows = []
    for r in res:
        c = obs.conds.iloc[[r["i"]]]
        th, tr = r["theta"][None, :], r["theta_ref"][None, :]
        rows.append(dict(split=split, condition_id=r["condition_id"], lam=r["lam"], prior=r["prior"],
                         beta=float(c.beta.iloc[0]), err_pinn=float(flow_err(th, c)[0]), err_fit=float(flow_err(tr, c)[0]),
                         dist_pinn_fit=float(flow_curve_distance(th, tr, c)[0]),
                         dtheta_max=float(np.max(np.abs(r["theta"] - r["theta_ref"]))),
                         beta_hat=r["theta"][0], n_hat=r["theta"][1], kappa_hat=r["theta"][2],
                         data_rms=r["data_rms"], phys_rms=r["phys_rms"], nfev=r["nfev"], t_pinn_s=r["t_pinn"],
                         t_fit_s=r["t_ref"]))
    return pd.DataFrame(rows)


def sweep(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("val", i, lam, False) for lam in LAMBDAS for i in range(N_VAL)]
    with ProcessPoolExecutor(workers) as ex:
        d = _table(list(ex.map(_task, jobs)), "val")
    s = d.groupby("lam").agg(median_err=("err_pinn", "median"), median_err_ls=("err_fit", "median"),
                             median_dist_to_ls=("dist_pinn_fit", "median"), median_phys_rms=("phys_rms", "median"),
                             median_time_s=("t_pinn_s", "median")).reset_index()
    s.to_csv(OUT / "lambda_sweep.csv", index=False)
    print(s.round(4).to_string(index=False))


def run(workers):
    OUT.mkdir(parents=True, exist_ok=True)
    sw = pd.read_csv(OUT / "lambda_sweep.csv")
    lam = float(sw.loc[sw.median_err.idxmin(), "lam"])          # chosen on the validation profiles
    jobs = [("test", i, lam, pr) for pr in (False, True) for i in range(N_TEST)]
    with ProcessPoolExecutor(workers) as ex:
        d = _table(list(ex.map(_task, jobs)), "test")
    d.to_csv(OUT / "per_case.csv", index=False)
    rows = []
    for pr, g in d.groupby("prior"):
        for name, col in (("PINN with the Gaussian prior" if pr else "PINN", "err_pinn"),
                          ("MAP fit" if pr else "LS", "err_fit")):
            s = summarize(g[col].values)
            s.update(method=name, lam=lam, median_dist_pinn_to_fit=float(g.dist_pinn_fit.median()),
                     p90_dist_pinn_to_fit=float(g.dist_pinn_fit.quantile(0.9)),
                     share_within_1pct=float((g.dist_pinn_fit < 0.01).mean()),
                     median_time_s=float(g.t_pinn_s.median() if col == "err_pinn" else g.t_fit_s.median()),
                     median_time_ratio=float((g.t_pinn_s / g.t_fit_s).median()), median_nfev=float(g.nfev.median()))
            rows.append(s)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string(index=False))


def refine(workers):
    """The profiles on which the PINN (no prior) ended more than 1 % from the LS flow curve, again with five times
    the optimization budget: is the difference a different answer or an unfinished optimization?"""
    d = pd.read_csv(OUT / "per_case.csv")
    d = d[~d.prior]
    cfg = load_config(CFG)
    ids = list(load_observations(cfg, "test", 8, NOISE).conds.condition_id)
    far = d[d.dist_pinn_fit > 0.01]
    jobs = [("test", ids.index(c), float(d.lam.iloc[0]), False, 3000) for c in far.condition_id]
    with ProcessPoolExecutor(workers) as ex:
        r = _table(list(ex.map(_task, jobs)), "test")
    r = r.merge(far[["condition_id", "dist_pinn_fit", "err_pinn"]].rename(
        columns=dict(dist_pinn_fit="dist_before", err_pinn="err_pinn_before")), on="condition_id")
    r.to_csv(OUT / "refine.csv", index=False)
    print(f"{len(r)} profiles; within 1 % of LS after refinement: {(r.dist_pinn_fit < 0.01).sum()}; median distance "
          f"{r.dist_before.median():.4f} -> {r.dist_pinn_fit.median():.4f}; median time {r.t_pinn_s.median():.0f} s")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["sweep", "run", "refine"])
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    {"sweep": sweep, "run": run, "refine": refine}[a.part](a.workers)


if __name__ == "__main__":
    main()
