"""Sensor-count x noise grid. Synthetic data only.

python -m src.run_grid --config configs/conf_grid_noslip.yaml

For every (m, noise) cell of the config: plain NLS, MAP-NLS (training prior), and networks with lambda in
cfg["grid"]["lambdas"] (3 seeds each, trained for that cell) are evaluated on the same 500 test conditions.
Writes results/<name>/grid_per_case.csv (one row per method x cell x condition, MLPs averaged over seeds)
and results/<name>/grid_summary.csv (median + 95 % bootstrap CI per method x cell).
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.eval_map import prior_from_config
from src.evaluate import bootstrap_ci
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms
from src.train_synthetic import predict, train_one

ERR = ["err_tau_y_rel", "err_n_abs", "err_lnK_abs", "err_flowcurve_logrms"]


def errors(df):
    df["err_tau_y_rel"] = np.abs(df.tau_y_hat - df.tau_y) / df.tau_y
    df["err_n_abs"] = np.abs(df.n_hat - df.n)
    df["err_lnK_abs"] = np.abs(np.log(df.K_hat / df.K))
    df["err_flowcurve_logrms"] = flow_curve_log_rms(df.tau_y_hat, df.K_hat, df.n_hat, df.tau_y, df.K, df.n, df.tau_w)
    return df


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    model = cfg.get("model", "noslip")
    lo, hi = box_arrays(cfg["theta_box"], model)
    out = ROOT / "results" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for m in cfg["sensors"]["m"]:
        for nl in cfg["noise"]["levels"]:
            t0 = time.perf_counter()
            obs = load_observations(cfg, "test", m, nl)
            base = obs.conds[["condition_id", "tau_y", "K", "n", "tau_w"]].copy()
            prior = prior_from_config(cfg)
            prior["noise_rel"] = max(nl, 1e-3)  # MAP needs a noise scale; floor 0.1 % for the noise-free cell
            for name, pr in (("NLS", None), ("MAP-NLS", prior)):
                th = []
                for i, row in obs.conds.iterrows():
                    rng = derive_rng(cfg["seed"], "nls_starts", row.condition_id, m, nl, 0)
                    th.append(fit_profile(obs.x, obs.u_noisy[i], row.R, lo, hi, cfg["nls"]["n_starts"],
                                          cfg["nls"]["max_nfev"], rng, model, prior=pr)["theta"])
                th = np.array(th)
                ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], base.tau_w.values)
                rows.append(base.assign(method=name, m=m, noise=nl, tau_y_hat=ty, K_hat=K, n_hat=n))
            for lam in cfg["grid"]["lambdas"]:
                preds = []
                for seed in cfg["training_seeds"]:
                    net, std, _, _, _ = train_one(cfg, lam, seed, m, nl)
                    th, _, _ = predict(net, std, obs, n_timing=0)
                    preds.append(th)
                th = np.mean(preds, axis=0)  # seed-averaged in theta space
                ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], base.tau_w.values)
                name = "MLP" if lam == 0 else "MLP + physics loss"
                rows.append(base.assign(method=name, m=m, noise=nl, tau_y_hat=ty, K_hat=K, n_hat=n))
            print(f"cell m={m} noise={nl:g}: {time.perf_counter() - t0:.0f} s", flush=True)
    df = errors(pd.concat(rows, ignore_index=True))
    df.to_csv(out / "grid_per_case.csv", index=False)
    summ = []
    for (meth, m, nl), g in df.groupby(["method", "m", "noise"]):
        d = dict(method=meth, m=m, noise=nl, n_conditions=len(g))
        for c in ERR:
            med, a, b = bootstrap_ci(g[c].values, rng=derive_rng(cfg["seed"], "gridboot", meth, m, nl, c))
            d[f"{c}_median"], d[f"{c}_lo"], d[f"{c}_hi"] = med, a, b
        summ.append(d)
    s = pd.DataFrame(summ)
    s.to_csv(out / "grid_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.pivot_table(index=["noise", "m"], columns="method", values="err_flowcurve_logrms_median").round(4))


if __name__ == "__main__":
    main()
