"""Classical baseline: bounded multi-start nonlinear least squares with the exact forward model.

python -m src.fit_nls --config configs/mve.yaml [--split test]

For each profile solve  min_theta sum_i (u_HB(x_i; theta) - u_i_obs)^2  over the admissible
box, theta = (beta, n, kappa). Inputs are only what an experiment provides: sensor
radii, noisy velocities, R and tau_w (from the known G). No labels, no clean amplitudes.
Residuals are divided by the observed max |u| (a constant per profile; it does not move
the minimizer, it only conditions the solver).
"""
import argparse
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.models import get_spec

PARAM_NAMES = ("beta", "n", "kappa")


def box_arrays(theta_box, model="noslip"):
    names = get_spec(model)["names"]
    lo = np.array([theta_box[k][0] for k in names], dtype=float)
    hi = np.array([theta_box[k][1] for k in names], dtype=float)
    return lo, hi


def starts(lo, hi, n_starts, rng):
    """Start 0 = box centre; the rest uniform in the inner 80 % of the box."""
    pts = [0.5 * (lo + hi)]
    inner_lo, inner_hi = lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo)
    for _ in range(n_starts - 1):
        pts.append(rng.uniform(inner_lo, inner_hi))
    return np.array(pts)


def fit_profile(x, u_obs, R, lo, hi, n_starts=3, max_nfev=2000, rng=None, model="noslip", U_meas=None, prior=None,
                init=None):
    """Return dict with best theta, cost, per-start diagnostics.

    prior=None  -> plain least squares (maximum likelihood).
    init=array of start points (k x d) -> use these starts instead of the box-centre + random starts
    (used by src/hybrid.py to start from a network prediction).
    prior=dict(mu, sd, noise_rel) -> MAP fit: velocity residuals are divided by the assumed noise level
    (noise_rel x observed max |u|) and Gaussian prior residuals (theta - mu)/sd are appended. mu, sd are the
    mean and std of the networks' training parameters, a Gaussian approximation of the networks' prior knowledge.
    """
    v_obs = np.asarray(u_obs, dtype=float) / R  # work in u/R [1/s]
    scale = max(np.max(np.abs(v_obs)), 1e-300)
    eps = 1e-9  # keep strictly inside (beta < 1, n > 0) for the closed form

    spec = get_spec(model)
    names = spec["names"]
    x = np.asarray(x, dtype=float)

    from src.models import bulk_v

    if prior is not None:
        scale = scale * prior["noise_rel"]  # residuals in units of the assumed noise std
        mu, sd = np.asarray(prior["mu"], float), np.asarray(prior["sd"], float)

    def resid(th):
        r = (spec["fn"](x, th[None, :])[0][0] - v_obs) / scale
        if prior is not None:
            r = np.append(r, (th - mu) / sd)
        if U_meas is not None:  # measured bulk velocity as one extra data point (bulk-velocity variant)
            r = np.append(r, (bulk_v(th, model)[0] - U_meas / R) / scale)
        return r

    def jac(th):
        J = spec["fn"](x, th[None, :])[1][0] / scale
        if prior is not None:
            J = np.vstack([J, np.diag(1.0 / sd)])
        if U_meas is not None:
            h = 1e-7 * np.maximum(1.0, np.abs(th))
            row = [(bulk_v(th + e, model)[0] - bulk_v(th - e, model)[0]) / (2 * hk)
                   for hk, e in zip(h, np.diag(h))]
            J = np.vstack([J, np.array(row) / scale])
        return J

    rng = rng if rng is not None else np.random.default_rng(0)
    best, nfev_total, n_success = None, 0, 0
    t0 = time.perf_counter()
    th_starts = starts(lo, hi, n_starts, rng) if init is None else np.clip(np.atleast_2d(init), lo + 1e-6, hi - 1e-6)
    for th0 in th_starts:
        res = least_squares(resid, th0, jac=jac, bounds=(lo + eps, hi - eps), method="trf",
                            x_scale="jac", max_nfev=max_nfev, xtol=1e-12, ftol=1e-12, gtol=1e-12)
        nfev_total += res.nfev + (res.njev or 0)
        n_success += int(res.success)
        if best is None or res.cost < best.cost:
            best = res
    elapsed = time.perf_counter() - t0
    th = best.x
    span = hi - lo
    at_bound = (th - lo < 1e-3 * span) | (hi - th < 1e-3 * span)
    return dict(theta=th, cost=float(best.cost), success=bool(best.success), n_success=n_success,
                nfev=int(nfev_total), time_s=elapsed, bound_hit=bool(at_bound.any()),
                bound_hit_params="|".join(p for p, b in zip(names, at_bound) if b))


def run(cfg, split="test", m=None, noise=None, replicate=0, tag=None):
    model = cfg.get("model", "noslip")
    lo, hi = box_arrays(cfg["theta_box"], model)
    rows = []
    obs = load_observations(cfg, split=split, m=m, noise=noise, replicate=replicate)
    for i, row in obs.conds.iterrows():
        rng = derive_rng(cfg["seed"], "nls_starts", row.condition_id, obs.m, obs.noise, replicate)
        r = fit_profile(obs.x, obs.u_noisy[i], row.R, lo, hi, cfg["nls"]["n_starts"], cfg["nls"]["max_nfev"], rng, model)
        b, n, k = r["theta"][:3]
        phi = r["theta"][3] if model == "slip" else 0.0
        ty, K, nn = ph.physical_from_theta(b, n, k, row.tau_w)
        rows.append(dict(condition_id=row.condition_id, material_id=row.material_id, method="NLS (3-start)",
                         m=obs.m, noise=obs.noise, replicate=replicate, split=split,
                         beta_hat=b, n_hat=float(nn), kappa_hat=k, phi_hat=phi, tau_y_hat=float(ty), K_hat=float(K), model=model,
                         nls_success=r["success"], nls_n_success=r["n_success"], nls_cost=r["cost"],
                         nls_bound_hit=r["bound_hit"], nls_bound_params=r["bound_hit_params"],
                         nls_nfev=r["nfev"], evaluation_latency_ms=1e3 * r["time_s"], seed=-1))
    return pd.DataFrame(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", default="test")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = ROOT / "results" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    for m in cfg["sensors"]["m"]:
        for nl in cfg["noise"]["levels"]:
            df = run(cfg, args.split, m, nl)
            frames.append(df)
            print(f"m={m} noise={nl}: n={len(df)} success={df.nls_success.mean():.3f} "
                  f"bound_hit={df.nls_bound_hit.mean():.3f} median_ms={df.evaluation_latency_ms.median():.1f}")
    pd.concat(frames).to_csv(out / f"nls_predictions_{args.split}.csv", index=False)


if __name__ == "__main__":
    main()
