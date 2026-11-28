"""Sensor placement: eight points spread evenly over the radius versus eight points concentrated near the wall
(post hoc).

python -m src.layout_study run      # bound, networks, LS and MAP for both layouts and both generators
python -m src.layout_study summary  # medians, paired bootstrap intervals and the bound, per layout

Layouts (m = 8, both include the wall point, where slip shows):
  uniform  x_i = i / 7,              i = 0..7   (the paper's layout: axis to wall)
  wall     x_i = 0.5 + 0.5 i / 7,    i = 0..7   (outer half of the radius only)
For each layout the training, validation and test conditions of the paper are re-observed at the new points with the
generator's noise model (1 % of the centreline velocity) on a new RNG stream, three networks are trained with the
paper's settings (lambda = 1), and LS and the Gaussian MAP fit are run on the 500 test profiles. The Cramer-Rao bound on
the flow curve is evaluated for every test condition. Outputs: results/layout/{per_case,summary,paired_ci}.csv.
"""
import argparse
import time

import numpy as np
import pandas as pd

from src.config import ROOT, derive_rng, load_config
from src.data import ObsSet, load_observations
from src.eval_map import prior_from_config
from src.fit_nls import box_arrays
from src.generalization import fit_all, flow_err, predict_theta
from src.metrics import wall_shear_rate
from src.models import get_spec, theta_columns
from src.sensor_sampling import observe
from src.train_synthetic import train_one

OUT = ROOT / "results" / "layout"
NOISE = 0.01
LAYOUTS = {"uniform": np.arange(8) / 7, "wall": 0.5 + 0.5 * np.arange(8) / 7}
SEEDS = [0, 1, 2]


def reobserve(cfg, obs, x, tag):
    clean, noisy = observe(obs.conds, x, NOISE, cfg["seed"], tag=tag, model=cfg.get("model", "noslip"))
    return ObsSet(conds=obs.conds, x=x, u_noisy=noisy, u_clean=clean, m=len(x), noise=NOISE)


def flow_curve_bound(x, c, model):
    """Cramer-Rao bound on the log flow curve (RMS over the two decades of Eq. 3) for one condition, noise 1 % of the
    centreline velocity. Returns inf where the Fisher information is singular."""
    names = list(get_spec(model)["names"])
    th = np.array([[c[k] for k in names]], dtype=float)
    v, J = get_spec(model)["fn"](x, th)
    vc = get_spec(model)["fn"](np.array([0.0]), th)[0][0, 0]
    F = J[0].T @ J[0] / (NOISE * vc) ** 2
    if np.linalg.cond(F) > 1e12:
        return np.inf
    C = np.linalg.inv(F)
    gw = wall_shear_rate(c.tau_y, c.K, c.n, c.tau_w)
    gd = gw * 10.0 ** np.linspace(-2, 0, 50)
    a = np.exp(c.kappa) * gd ** c.n
    den = c.beta + a
    g = np.zeros((len(gd), len(names)))
    g[:, 0], g[:, 1], g[:, 2] = 1 / den, a * np.log(gd) / den, a / den  # d ln tau / d(beta, n, kappa)
    return float(np.sqrt(np.mean(np.einsum("ij,jk,ik->i", g, C, g))))


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, meta = [], []
    for name in ("conf_noslip", "conf_slip"):
        cfg = load_config(f"configs/{name}.yaml")
        model = cfg.get("model", "noslip")
        lo, hi = box_arrays(cfg["theta_box"], model)
        prior = prior_from_config(cfg)
        base = {s: load_observations(cfg, s, 8, NOISE) for s in ("train", "val", "test")}
        for lay, x in LAYOUTS.items():
            obs = {s: reobserve(cfg, o, x, f"layout_{s}") for s, o in base.items()}
            te = obs["test"]
            nets, t0 = [], time.perf_counter()
            for seed in SEEDS:
                net, std, _, m_, _ = train_one(cfg, 1.0, seed, tr=obs["train"], va=obs["val"])
                nets.append((net, std))
                meta.append(dict(generator=name, layout=lay, **m_))
            preds = {"Network": predict_theta(nets, te)}
            preds["LS, 3 starts"] = fit_all(te, cfg, model, lo, hi, None, "layout_ls")
            preds["MAP, Gaussian prior"] = fit_all(te, cfg, model, lo, hi, prior, "layout_map")
            bound = [flow_curve_bound(x, r, model) for _, r in te.conds.iterrows()]
            for meth, th in preds.items():
                rows.append(pd.DataFrame(dict(generator=name, layout=lay, method=meth,
                                              condition_id=te.conds.condition_id, beta=te.conds.beta.values,
                                              err=flow_err(th, te.conds), bound=bound)))
            print(f"{name} / {lay}: done in {time.perf_counter() - t0:.0f} s", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)
    pd.DataFrame(meta).to_csv(OUT / "network_meta.csv", index=False)


def summary():
    per = pd.read_csv(OUT / "per_case.csv")
    rows = []
    for (gen, lay, meth), q in per.groupby(["generator", "layout", "method"]):
        b = q.bound  # inf where the bound does not exist; medians remain finite
        rows.append(dict(generator=gen, layout=lay, method=meth, median=q.err.median(),
                         median_small_plug=q.err[q.beta < 0.15].median(), median_large_plug=q.err[q.beta >= 0.15].median(),
                         share_gt_10pct=float(np.mean(q.err > 0.1)), bound_median=float(b.median()),
                         bound_median_small_plug=float(b[q.beta < 0.15].median()),
                         bound_median_large_plug=float(b[q.beta >= 0.15].median()), n=len(q)))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    ci = []
    for (gen, meth), q in per.groupby(["generator", "method"]):
        u = q[q.layout == "uniform"].set_index("condition_id").err
        w = q[q.layout == "wall"].set_index("condition_id").err.loc[u.index]
        idx = derive_rng(20261029, "layout_ci", gen, meth).integers(0, len(u), (5000, len(u)))
        boot = np.array([np.median(w.values[i]) - np.median(u.values[i]) for i in idx])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ci.append(dict(generator=gen, method=meth, wall_minus_uniform_median=np.median(w) - np.median(u), ci_lo=lo,
                       ci_hi=hi))
    ci = pd.DataFrame(ci)
    ci.to_csv(OUT / "paired_ci.csv", index=False)
    pd.set_option("display.width", 220)
    print((s.set_index(["generator", "layout", "method"]).drop(columns="n") * 100).round(2).to_string())
    print((ci.set_index(["generator", "method"]) * 100).round(2).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["run", "summary"])
    a = ap.parse_args(argv)
    {"run": run, "summary": summary}[a.part]()


if __name__ == "__main__":
    main()
