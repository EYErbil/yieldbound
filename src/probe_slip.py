"""Controlled domain-shift probe: apparent wall slip (synthetic only).

python -m src.probe_slip --config configs/mve.yaml

Motivation: the only accessible experimental HB pipe profiles (Hadj Arab et al. 2024,
Figs 5-7) show a non-zero velocity at r = R. Here the SAME held-out synthetic test
profiles (same noise draws) receive a uniform slip velocity u_s = f * u_c(no-slip),
f in {0, 0.1, 0.25, 0.5}, and are passed unchanged to the no-slip NLS and to the
no-slip-trained MLPs. Nothing is retrained or refit to the shift.
This is a SYNTHETIC mismatch experiment, not an experimental result.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.fit_nls import box_arrays, fit_profile
from src.mlp import MLP, Standardizer, features

FRACS = [0.0, 0.1, 0.25, 0.5]


def load_checkpoint(path):
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    n_p = len([k for k in z.files if k.startswith("p")])
    params = [z[f"p{i}"] for i in range(n_p)]
    nW = n_p // 2
    net = MLP.__new__(MLP)
    net.W, net.b = params[:nW], params[nW:]
    net.lo, net.hi = z["lo"], z["hi"]
    std = Standardizer.__new__(Standardizer)
    std.mu, std.sd = z["std_mu"], z["std_sd"]
    return net, std, meta


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    res = ROOT / "results" / cfg["name"]
    lam_star = json.loads((res / "compute_cost.json").read_text())["lambda_star"]
    obs = load_observations(cfg, "test")
    lo, hi = box_arrays(cfg["theta_box"])
    noise_part = obs.u_noisy - obs.u_clean
    rows = []
    for f in FRACS:
        u_s = f * obs.conds.u_center.values[:, None]
        u_obs = obs.u_clean + u_s + noise_part
        th_list = {}
        # NLS
        th = []
        for i, row in obs.conds.iterrows():
            rng = derive_rng(cfg["seed"], "nls_starts", row.condition_id, obs.m, obs.noise, 0)
            th.append(fit_profile(obs.x, u_obs[i], row.R, lo, hi, cfg["nls"]["n_starts"], cfg["nls"]["max_nfev"], rng)["theta"])
        th_list[("NLS (3-start)", -1)] = np.array(th)
        # MLPs
        for lam, name in ((0.0, "MLP (L_param)"), (lam_star, "MLP (L_param + λ L_phys)")):
            for seed in cfg["training_seeds"]:
                net, std, _ = load_checkpoint(ROOT / "checkpoints" / cfg["name"] / f"mlp_lam{lam:g}_seed{seed}.npz")
                X, _, _ = features(obs.x, u_obs, obs.conds.R.values)
                th_list[(name, seed)], _ = net.forward(std(X))
        for (name, seed), T in th_list.items():
            ty, K, n = ph.physical_from_theta(T[:, 0], T[:, 1], T[:, 2], obs.conds.tau_w.values)
            rows.append(pd.DataFrame(dict(
                condition_id=obs.conds.condition_id, method=name, seed=seed, slip_frac=f,
                tau_y_hat=ty, K_hat=K, n_hat=n,
                err_tau_y_signed=(ty - obs.conds.tau_y.values) / obs.conds.tau_y.values,
                err_n_signed=n - obs.conds.n.values,
                err_lnK_signed=np.log(K / obs.conds.K.values))))
    df = pd.concat(rows, ignore_index=True)
    df.to_csv(res / "slip_probe_predictions.csv", index=False)
    pc = df.groupby(["method", "slip_frac", "condition_id"], as_index=False)[
        ["err_tau_y_signed", "err_n_signed", "err_lnK_signed"]].mean()
    summ = pc.groupby(["method", "slip_frac"]).agg(
        tau_y_signed_median=("err_tau_y_signed", "median"),
        tau_y_abs_median=("err_tau_y_signed", lambda v: np.median(np.abs(v))),
        n_signed_median=("err_n_signed", "median"),
        n_abs_median=("err_n_signed", lambda v: np.median(np.abs(v))),
        lnK_signed_median=("err_lnK_signed", "median"),
        lnK_abs_median=("err_lnK_signed", lambda v: np.median(np.abs(v))),
        n_conditions=("condition_id", "nunique")).reset_index()
    summ.to_csv(res / "slip_probe_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(summ.round(3).to_string())


if __name__ == "__main__":
    main()
