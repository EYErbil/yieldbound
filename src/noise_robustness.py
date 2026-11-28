"""Measurement errors the estimators were not built for.

python -m src.noise_robustness

Every estimator in the paper assumes independent Gaussian noise of 1 % of the centreline velocity and exact probe
positions. Real velocimetry departs from this: the uncertainty is larger near the wall, occasional readings are far
off, and the radial position of each reading is known only to a fraction of a millimetre. This script applies the
paper's estimators, unchanged and without retraining, to the Table 2 test conditions (m = 8) observed with

  as in training    Gaussian, 1 % of the centreline velocity                      (reproduces Table 2)
  near-wall noise   Gaussian, standard deviation rising linearly from 1 % at the axis to 3 % at the wall
  heavy tails       Student-t with 3 degrees of freedom, scaled to a standard deviation of 1 %
  one outlier       1 % Gaussian noise, and one reading (random position) displaced by 5 %
  position error    1 % Gaussian noise, and each reading taken at x_i + d_i, d_i ~ N(0, 0.01), clipped to [0, 1],
                    while the estimators assume the nominal positions

Estimators: least squares, the MAP fit with the Gaussian prior, and the network (physics loss, three copies averaged).
Outputs: results/noise_robustness/per_case.csv, summary.csv and paired.csv (network minus MAP, paired bootstrap).
"""
import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import load_nets
from src.data import load_observations
from src.eval_map import prior_from_config
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.models import get_spec, theta_columns

OUT = ROOT / "results" / "noise_robustness"
S = 0.01
SCENARIOS = ("as in training", "near-wall noise", "heavy tails", "one outlier", "position error")
N_BOOT = 5000


def observe(cfg, obs, scenario):
    """Noisy velocities [m/s] at the nominal positions for one scenario."""
    if scenario == "as in training":
        return obs.u_noisy
    model = cfg.get("model", "noslip")
    c = obs.conds
    th = c[theta_columns(model)].values.astype(float)
    x = obs.x
    out = np.empty_like(obs.u_clean)
    for i, cid in enumerate(c.condition_id.values):
        rng = derive_rng(cfg["seed"], "noise_robustness", scenario, cid)
        uc, R = c.u_center.values[i], c.R.values[i]
        if scenario == "near-wall noise":
            out[i] = obs.u_clean[i] + rng.normal(0.0, 1.0, len(x)) * S * uc * (1.0 + 2.0 * x)
        elif scenario == "heavy tails":
            out[i] = obs.u_clean[i] + rng.standard_t(3, len(x)) / np.sqrt(3.0) * S * uc
        elif scenario == "one outlier":
            e = rng.normal(0.0, S * uc, len(x))
            e[rng.integers(len(x))] += rng.choice([-1.0, 1.0]) * 0.05 * uc
            out[i] = obs.u_clean[i] + e
        elif scenario == "position error":
            xa = np.clip(x + rng.normal(0.0, 0.01, len(x)), 0.0, 1.0)
            out[i] = get_spec(model)["fn"](xa, th[i:i + 1])[0][0] * R + rng.normal(0.0, S * uc, len(x))
        else:
            raise ValueError(scenario)
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("conf_noslip", "conf_slip"):
        cfg = load_config(f"configs/{name}.yaml")
        model = cfg.get("model", "noslip")
        obs = load_observations(cfg, "test", 8, S)
        c = obs.conds
        nets = load_nets(name)
        lo, hi = box_arrays(cfg["theta_box"], model)
        prior = prior_from_config(cfg)
        for sc in SCENARIOS:
            U = observe(cfg, obs, sc)
            X, _, _ = features(obs.x, U, c.R.values)
            est = {"Network": np.mean([net.forward(std(X))[0] for net, std in nets], axis=0)}
            for meth, pr in (("LS", None), ("MAP, Gaussian prior", prior)):
                th = []
                for i, row in c.iterrows():
                    rng = derive_rng(cfg["seed"], "nls_starts", row.condition_id, 8, S, 0)
                    th.append(fit_profile(obs.x, U[i], row.R, lo, hi, cfg["nls"]["n_starts"], cfg["nls"]["max_nfev"],
                                          rng, model, prior=pr)["theta"])
                est[meth] = np.array(th)
            for meth, th in est.items():
                ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], c.tau_w.values)
                e = flow_curve_log_rms(ty, K, n, c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)
                rows.append(pd.DataFrame(dict(generator=name, scenario=sc, method=meth, condition_id=c.condition_id,
                                              beta=c.beta.values, err=e)))
            print(name, sc, {k: round(float(np.median(q.err)), 4) for q in rows[-3:] for k in [q.method.iloc[0]]},
                  flush=True)
    per = pd.concat(rows, ignore_index=True)
    per.to_csv(OUT / "per_case.csv", index=False)
    summ = per.groupby(["generator", "scenario", "method"], sort=False).err.agg(
        median="median", rms=lambda e: float(np.sqrt(np.mean(e ** 2))), share_gt_10pct=lambda e: float(np.mean(e > 0.1)),
        n="size").reset_index()
    summ.to_csv(OUT / "summary.csv", index=False)
    paired = []
    for (gen, sc), q in per.groupby(["generator", "scenario"], sort=False):
        p = q.pivot(index="condition_id", columns="method", values="err")
        a, b = p["Network"].values, p["MAP, Gaussian prior"].values
        idx = derive_rng(20261121, "noise_robustness_boot", gen, sc).integers(0, len(a), (N_BOOT, len(a)))
        for stat, f in (("median", np.median), ("share_gt_10pct", lambda e: np.mean(e > 0.1))):
            boot = np.array([f(a[i]) - f(b[i]) for i in idx])
            lo_, hi_ = np.percentile(boot, [2.5, 97.5])
            paired.append(dict(generator=gen, scenario=sc, statistic=stat, network_minus_map=f(a) - f(b), ci_lo=lo_,
                               ci_hi=hi_))
    pd.DataFrame(paired).to_csv(OUT / "paired.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.pivot_table(index=["generator", "scenario"], columns="method", values=["median", "share_gt_10pct"],
                           sort=False).round(4).to_string())
    print(pd.DataFrame(paired).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
