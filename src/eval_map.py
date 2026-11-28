"""MAP curve fitting: does prior knowledge alone explain the networks' advantage? (synthetic benchmarks)

python -m src.eval_map --config configs/conf_slip.yaml

MAP-NLS = the same 3-start bounded least squares, plus a Gaussian prior on theta whose mean/std are those of
the networks' TRAINING parameters, and velocity residuals scaled by the training noise level. So it has exactly
the information a network trained on that data has, but no learning.
Writes results/<name>/map_nls_predictions_test.csv and map_vs_others_test.csv.
"""
import argparse

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.evaluate import bootstrap_ci
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms
from src.models import theta_columns


def prior_from_config(cfg):
    model = cfg.get("model", "noslip")
    cond = pd.read_csv(ROOT / "data" / "synthetic" / cfg["name"] / "conditions.csv")
    tr = cond[cond.split == "train"][theta_columns(model)]
    return dict(mu=tr.mean().values, sd=tr.std().values, noise_rel=cfg["noise"]["levels"][0])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    model = cfg.get("model", "noslip")
    res = ROOT / "results" / cfg["name"]
    prior = prior_from_config(cfg)
    lo, hi = box_arrays(cfg["theta_box"], model)
    obs = load_observations(cfg, "test")
    rows = []
    for i, row in obs.conds.iterrows():
        rng = derive_rng(cfg["seed"], "nls_starts", row.condition_id, obs.m, obs.noise, 0)
        r = fit_profile(obs.x, obs.u_noisy[i], row.R, lo, hi, cfg["nls"]["n_starts"], cfg["nls"]["max_nfev"], rng,
                        model, prior=prior)
        ty, K, n = ph.physical_from_theta(*r["theta"][:3], row.tau_w)
        rows.append(dict(condition_id=row.condition_id, method="MAP-NLS (training prior)", tau_y_hat=float(ty),
                         K_hat=float(K), n_hat=float(n), tau_y_true=row.tau_y, K_true=row.K, n_true=row.n,
                         tau_w=row.tau_w, latency_ms=1e3 * r["time_s"]))
    m = pd.DataFrame(rows)
    m["err_tau_y_rel"] = np.abs(m.tau_y_hat - m.tau_y_true) / m.tau_y_true
    m["err_n_abs"] = np.abs(m.n_hat - m.n_true)
    m["err_flowcurve_logrms"] = flow_curve_log_rms(m.tau_y_hat, m.K_hat, m.n_hat, m.tau_y_true, m.K_true, m.n_true, m.tau_w)
    m.to_csv(res / "map_nls_predictions_test.csv", index=False)

    # compare with the already-evaluated methods (per condition; MLPs averaged over seeds)
    pc = pd.read_csv(res / "per_case_predictions_test.csv").groupby(["method", "condition_id"], as_index=False)[
        ["err_tau_y_rel", "err_n_abs", "err_flowcurve_logrms"]].mean()
    allm = pd.concat([pc, m[["method", "condition_id", "err_tau_y_rel", "err_n_abs", "err_flowcurve_logrms"]]])
    out = []
    for meth, g in allm.groupby("method"):
        d = dict(method=meth)
        for c in ("err_tau_y_rel", "err_n_abs", "err_flowcurve_logrms"):
            med, lo_, hi_ = bootstrap_ci(g[c].values, rng=np.random.default_rng(0))
            d[f"{c}_median"], d[f"{c}_ci"] = med, f"[{lo_:.4f}, {hi_:.4f}]"
        out.append(d)
    A = m.set_index("condition_id").err_flowcurve_logrms
    for other in ("MLP (L_param)", "MLP (L_param + λ L_phys)", "NLS (3-start)"):
        B = pc[pc.method == other].set_index("condition_id").err_flowcurve_logrms.loc[A.index]
        med, lo_, hi_ = bootstrap_ci((A - B).values, rng=np.random.default_rng(1))
        out.append(dict(method=f"paired: MAP-NLS minus {other} (flow curve)", err_flowcurve_logrms_median=med,
                        err_flowcurve_logrms_ci=f"[{lo_:.4f}, {hi_:.4f}]"))
    o = pd.DataFrame(out)
    o.to_csv(res / "map_vs_others_test.csv", index=False)
    pd.set_option("display.width", 220)
    print(o.round(4).to_string(index=False))
    print("median MAP latency [ms]:", round(m.latency_ms.median(), 1))


if __name__ == "__main__":
    main()
