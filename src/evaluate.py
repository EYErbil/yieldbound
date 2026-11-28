"""Evaluate saved predictions against generator truth (synthetic only).

python -m src.evaluate --config configs/mve.yaml

Metrics (reported separately):
  tau_y : relative error |tau_y_hat - tau_y| / tau_y
  n     : absolute error |n_hat - n|
  K     : log error |ln K_hat - ln K|  (K has units Pa s^n; raw differences across n are not comparable)
  recon : RMSE between predicted and clean dense profile / clean centreline velocity
          (uses the clean dense curve -> available for synthetic evaluation only)
  fit   : RMSE at the sensors vs the NOISY observations / observed max |u|
Uncertainty: bootstrap over independent test conditions (each synthetic condition is
its own material state, so condition-level resampling IS material-level resampling);
for MLPs, per-condition errors are first averaged over training seeds.
lambda for the physics-guided MLP is selected on VALIDATION mean L_param only.
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import ROOT, derive_rng, load_config
from src.data import load_dense, load_observations
from src.metrics import flow_curve_log_rms
from src.models import get_spec

REQUIRED = ["material_id", "profile_id", "source", "split", "m", "noise", "method", "seed", "tau_y_true", "K_true",
            "n_true", "tau_y_hat", "K_hat", "n_hat", "nls_success", "training_material_states_k",
            "evaluation_latency_ms", "reference_label_type"]


def add_errors(pred, cfg, split):
    conds = pd.read_csv(ROOT / "data" / "synthetic" / cfg["name"] / "conditions.csv").set_index("condition_id")
    t = conds.loc[pred.condition_id]
    pred = pred.copy()
    pred["tau_y_true"], pred["K_true"], pred["n_true"] = t.tau_y.values, t.K.values, t.n.values
    pred["beta_true"] = t.beta.values
    pred["err_tau_y_rel"] = np.abs(pred.tau_y_hat - pred.tau_y_true) / pred.tau_y_true
    pred["err_n_abs"] = np.abs(pred.n_hat - pred.n_true)
    pred["err_lnK_abs"] = np.abs(np.log(pred.K_hat / pred.K_true))
    pred["err_flowcurve_logrms"] = flow_curve_log_rms(pred.tau_y_hat, pred.K_hat, pred.n_hat, pred.tau_y_true,
                                                      pred.K_true, pred.n_true, t.tau_w.values)
    # reconstruction errors
    xd, dense = load_dense(cfg)
    model = cfg.get("model", "noslip")
    obs = {}
    rec, fit = [], []
    for _, r in pred.iterrows():
        key = (r.m, r.noise)
        if key not in obs:
            o = load_observations(cfg, split, int(r.m), float(r.noise))
            obs[key] = (o, dict(zip(o.conds.condition_id, range(len(o.conds)))))
        o, ix = obs[key]
        R = t.R.iloc[0]
        th = np.array([[r.beta_hat, r.n_hat, r.kappa_hat] + ([r.phi_hat] if model == "slip" else [])])
        ud = get_spec(model)["fn"](xd, th)[0][0] * R
        uc = dense.loc[r.condition_id].values
        rec.append(np.sqrt(np.mean((ud - uc) ** 2)) / uc[0])
        i = ix[r.condition_id]
        us = get_spec(model)["fn"](o.x, th)[0][0] * R
        fit.append(np.sqrt(np.mean((us - o.u_noisy[i]) ** 2)) / np.max(np.abs(o.u_noisy[i])))
    pred["err_recon_dense_rel"] = rec
    pred["err_fit_sensors_rel"] = fit
    pred["profile_id"] = pred.condition_id + "_rep" + pred.replicate.astype(str)
    pred["source"] = "synthetic_analytical"
    pred["reference_label_type"] = "generator_truth"
    pred["training_material_states_k"] = "NA"  # no experimental training states in synthetic MVE
    if "nls_success" not in pred:
        pred["nls_success"] = "NA"
    pred["nls_success"] = pred["nls_success"].fillna("NA")
    return pred


def per_condition(pred):
    """Average over seeds -> one error per (method, condition)."""
    cols = ["err_tau_y_rel", "err_n_abs", "err_lnK_abs", "err_flowcurve_logrms", "err_recon_dense_rel", "err_fit_sensors_rel"]
    return pred.groupby(["method", "condition_id"], as_index=False)[cols].mean()


def bootstrap_ci(values, stat=np.median, n_boot=2000, rng=None, alpha=0.05):
    rng = rng if rng is not None else np.random.default_rng(0)
    values = np.asarray(values)
    bs = [stat(values[rng.integers(0, len(values), len(values))]) for _ in range(n_boot)]
    return float(stat(values)), float(np.quantile(bs, alpha / 2)), float(np.quantile(bs, 1 - alpha / 2))


def summarize(pc, cfg):
    rows = []
    for method, g in pc.groupby("method"):
        row = dict(method=method, n_conditions=len(g))
        for c in ["err_tau_y_rel", "err_n_abs", "err_lnK_abs", "err_flowcurve_logrms", "err_recon_dense_rel", "err_fit_sensors_rel"]:
            med, lo, hi = bootstrap_ci(g[c].values, rng=derive_rng(cfg["seed"], "boot", method, c))
            row[f"{c}_median"], row[f"{c}_ci_lo"], row[f"{c}_ci_hi"] = med, lo, hi
        rows.append(row)
    return pd.DataFrame(rows)


def paired_diff(pc, a, b, col, cfg):
    """Median of per-condition paired differences (a - b) with bootstrap CI."""
    A = pc[pc.method == a].set_index("condition_id")[col]
    B = pc[pc.method == b].set_index("condition_id")[col]
    d = (A - B.loc[A.index]).values
    med, lo, hi = bootstrap_ci(d, rng=derive_rng(cfg["seed"], "paired", a, b, col))
    return dict(a=a, b=b, metric=col, median_diff=med, ci_lo=lo, ci_hi=hi, frac_a_better=float(np.mean(d < 0)))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = ROOT / "results" / cfg["name"]
    nls_all = pd.read_csv(out / "nls_predictions_test.csv")
    mlp = pd.read_csv(out / "mlp_predictions_all.csv")
    # compare at matched (m, noise): MLPs are trained for the first m and first noise level of the config
    m0, nl0 = cfg["sensors"]["m"][0], cfg["noise"]["levels"][0]
    assert set(mlp.m.unique()) == {m0} and np.allclose(mlp.noise.unique(), nl0)
    nls = nls_all[(nls_all.m == m0) & np.isclose(nls_all.noise, nl0)].copy()
    assert nls.condition_id.is_unique
    tr = pd.read_csv(out / "mlp_training_all.csv")

    # lambda selection on validation only
    sel = tr[tr.lam > 0].groupby("lam").val_L_param.mean()
    lam_star = float(sel.idxmin())
    val_table = tr.groupby("lam").agg(val_L_param_mean=("val_L_param", "mean"), val_L_param_sd=("val_L_param", "std"),
                                      train_time_s_mean=("train_time_s", "mean"), best_epoch_mean=("best_epoch", "mean"))
    print("validation L_param by lambda:\n", val_table.round(4), "\nselected lambda* =", lam_star)

    mlp_test = mlp[(mlp.split == "test") & ((mlp.lam == 0) | (mlp.lam == lam_star))]
    allp = pd.concat([nls, mlp_test], ignore_index=True)
    allp = add_errors(allp, cfg, "test")
    keep = REQUIRED + [c for c in allp.columns if c not in REQUIRED]
    allp[keep].to_csv(out / "per_case_predictions_test.csv", index=False)

    pc = per_condition(allp)
    summ = summarize(pc, cfg)
    summ.to_csv(out / "summary_test.csv", index=False)
    diffs = []
    for col in ["err_tau_y_rel", "err_n_abs", "err_lnK_abs", "err_flowcurve_logrms", "err_recon_dense_rel"]:
        diffs.append(paired_diff(pc, "MLP (L_param + λ L_phys)", "MLP (L_param)", col, cfg))
        diffs.append(paired_diff(pc, "MLP (L_param)", "NLS (3-start)", col, cfg))
        diffs.append(paired_diff(pc, "MLP (L_param + λ L_phys)", "NLS (3-start)", col, cfg))
    pd.DataFrame(diffs).to_csv(out / "paired_differences_test.csv", index=False)

    # compute cost
    gen = json.loads((ROOT / "data" / "synthetic" / cfg["name"] / "manifest.json").read_text())
    cost = dict(
        nls_median_ms_per_profile=float(nls.evaluation_latency_ms.median()),
        nls_median_function_evals=float(nls.nls_nfev.median()),
        mlp_single_profile_ms=float(mlp_test.evaluation_latency_ms.median()),
        mlp_batched_ms_per_profile=float(mlp_test.batched_latency_ms.median()),
        synthetic_generation_s=gen["generation_wall_time_s"],
        mlp_train_s_lam0=float(tr[tr.lam == 0].train_time_s.mean()),
        mlp_train_s_lamstar=float(tr[tr.lam == lam_star].train_time_s.mean()),
        lambda_star=lam_star,
        hardware="cloud sandbox CPU (2 vCPU), NumPy/SciPy single-thread-ish; same machine for all methods",
    )
    per_q_saving = cost["nls_median_ms_per_profile"] - cost["mlp_single_profile_ms"]
    cost["break_even_queries_lam0"] = (1e3 * (cost["synthetic_generation_s"] + cost["mlp_train_s_lam0"]) / per_q_saving
                                       if per_q_saving > 0 else None)
    (out / "compute_cost.json").write_text(json.dumps(cost, indent=2))
    val_table.to_csv(out / "lambda_selection_val.csv")
    pd.set_option("display.width", 200)
    print(summ[["method", "n_conditions"] + [c for c in summ.columns if c.endswith("_median")]].round(4).to_string())
    print(pd.DataFrame(diffs).round(4).to_string())
    print(json.dumps(cost, indent=1))


if __name__ == "__main__":
    main()
