"""Zero-shot evaluation on the digitized Hadj Arab et al. (2024) profiles.

python -m src.eval_experimental

Nothing here is trained or tuned on experimental data. Targets = vane-rheometer Table 1 only.
Methods (fixed before the experimental evaluation; the joint NLS fit, the prior baseline and MAP-NLS were added afterwards):
  NLS per profile   : model in {noslip, slip}; inputs = m sensors (x_i = i/(m-1), m in {8, 12}) or all digitized bins
  Joint NLS         : one HB law per fluid across its pressure drops (+ per-profile slip for 'slip')
  MLP               : trained on conf_noslip / conf_slip synthetic data (m = 8), lambda in {0, lambda*}, 3 seeds
Reference row (NOT independent, for context only): the authors' own per-profile fits (Tables 2-4).
Outputs: results/real/experimental_predictions.csv (per profile, per method, per seed) and
         results/real/experimental_summary_by_material.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.experimental_ingest import sample_at
from src.fit_joint import fit_material
from src.eval_map import prior_from_config
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.probe_slip import load_checkpoint

EXP = ROOT / "data" / "experimental"
OUT = ROOT / "results" / "real"
BOX = {"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0], "phi": [0.0, 3.0]}  # = conf configs


def _row(p, method, model, inputs, ty, K, n, seed=-1, extra=None):
    d = dict(material_id=p.material_id, profile_id=p.profile_id, method=method, model=model, inputs=inputs, seed=seed,
             tau_w=p.tau_w, tau_y_ref=p.tau_y_ref, K_ref=p.K_ref, n_ref=p.n_ref,
             reference_label_type=p.reference_label_type, tau_y_hat=float(ty), K_hat=float(K), n_hat=float(n),
             training_material_states_k=0, source=p.source)
    d.update(extra or {})
    return d


def run():
    prof = pd.read_csv(EXP / "hadjarab2024_profiles.csv")
    idx = pd.read_csv(EXP / "hadjarab2024_profile_index.csv")
    rows = []
    cfgs = {m: load_config(f"configs/conf_{m}.yaml") for m in ("noslip", "slip")}
    for _, p in idx.iterrows():
        d = prof[prof.profile_id == p.profile_id].sort_values("x")
        # --- per-profile NLS ---
        for model in ("noslip", "slip"):
            lo, hi = box_arrays(BOX, model)
            for inputs in ("m8", "m12", "dense"):
                if inputs == "dense":
                    x, u = d.x.values, d.u_m_per_s.values
                else:
                    m = int(inputs[1:])
                    x = np.arange(m) / (m - 1)
                    u, _ = sample_at(d, x)
                rng = derive_rng(20261026, "exp_nls", p.profile_id, model, inputs)
                r = fit_profile(x, u, p.R_m, lo, hi, 3, 2000, rng, model)
                ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
                rows.append(_row(p, f"NLS per-profile ({model})", model, inputs, ty, K, n,
                                 extra=dict(phi_hat=r["theta"][3] if model == "slip" else 0.0, latency_ms=1e3 * r["time_s"],
                                            nls_bound_params=r["bound_hit_params"])))
        # --- MAP-NLS: same fit + the networks' training prior (m = 8) ---
        for model, cfg in cfgs.items():
            prior = prior_from_config(cfg)
            lo, hi = box_arrays(BOX, model)
            x8m = np.arange(8) / 7
            u8m, _ = sample_at(d, x8m)
            r = fit_profile(x8m, u8m, p.R_m, lo, hi, 3, 2000, derive_rng(20261026, "exp_map", p.profile_id, model),
                            model, prior=prior)
            ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
            rows.append(_row(p, f"MAP-NLS ({model} prior)", model, "m8", ty, K, n,
                             extra=dict(phi_hat=r["theta"][3] if model == "slip" else 0.0, latency_ms=1e3 * r["time_s"])))
        # --- MLPs (m = 8) ---
        x8 = np.arange(8) / 7
        u8, _ = sample_at(d, x8)
        for model, cfg in cfgs.items():
            res = ROOT / "results" / cfg["name"]
            lam_star = json.loads((res / "compute_cost.json").read_text())["lambda_star"]
            for lam in (0.0, lam_star):
                for seed in cfg["training_seeds"]:
                    net, std, _ = load_checkpoint(ROOT / "checkpoints" / cfg["name"] / f"mlp_lam{lam:g}_seed{seed}.npz")
                    X, _, _ = features(x8, u8[None, :], np.array([p.R_m]))
                    th, _ = net.forward(std(X))
                    ty, K, n = ph.physical_from_theta(th[0, 0], th[0, 1], th[0, 2], p.tau_w)
                    name = f"MLP {model}-trained ({'L_param' if lam == 0 else 'L_param + λ L_phys'})"
                    rows.append(_row(p, name, model, "m8", ty, K, n, seed=seed,
                                     extra=dict(lam=lam, phi_hat=th[0, 3] if th.shape[1] > 3 else 0.0)))
        # --- prior-mean baseline: ignores the velocities, predicts the training-prior mean theta ---
        for model, cfg in cfgs.items():
            cond = pd.read_csv(ROOT / "data" / "synthetic" / cfg["name"] / "conditions.csv")
            mth = cond[cond.split == "train"][["beta", "n", "kappa"]].mean().values
            ty, K, n = ph.physical_from_theta(mth[0], mth[1], mth[2], p.tau_w)
            rows.append(_row(p, f"Prior mean, no data ({model} prior)", model, "none", ty, K, n))
        # --- authors' own fits (context only) ---
        rows.append(_row(p, "Authors' profile fit (velocity-derived, NOT independent)", "slip (authors)", "dense",
                         p.tau_y_fitted_authors, p.K_fitted_authors, p.n_fitted_authors))
    # --- joint NLS per material ---
    for mat, g in idx.groupby("material_id"):
        for model in ("noslip", "slip"):
            for inputs in ("m8", "dense"):
                plist = []
                for _, p in g.iterrows():
                    d = prof[prof.profile_id == p.profile_id].sort_values("x")
                    if inputs == "dense":
                        plist.append((d.x.values, d.u_m_per_s.values, p.G_Pa_per_m))
                    else:
                        x = np.arange(8) / 7
                        plist.append((x, sample_at(d, x)[0], p.G_Pa_per_m))
                r = fit_material(plist, g.R_m.iloc[0], slip=(model == "slip"),
                                 rng=derive_rng(20261026, "exp_joint", mat, model, inputs))
                for (_, p), us in zip(g.iterrows(), r["u_slip"]):
                    rows.append(_row(p, f"Joint NLS per fluid ({model})", model, inputs, r["tau_y"], r["K"], r["n"],
                                     extra=dict(u_slip_hat=us, joint_rmse_rel=r["rmse_rel"])))
    df = pd.DataFrame(rows)
    df["err_tau_y_rel"] = np.abs(df.tau_y_hat - df.tau_y_ref) / df.tau_y_ref
    df["err_tau_y_signed"] = (df.tau_y_hat - df.tau_y_ref) / df.tau_y_ref
    df["err_n_abs"] = np.abs(df.n_hat - df.n_ref)
    df["err_n_signed"] = df.n_hat - df.n_ref
    df["err_lnK_abs"] = np.abs(np.log(df.K_hat / df.K_ref))
    df["err_flowcurve_logrms"] = flow_curve_log_rms(df.tau_y_hat, df.K_hat, df.n_hat, df.tau_y_ref, df.K_ref, df.n_ref, df.tau_w)
    return df


def summarize(df):
    cols = ["err_tau_y_rel", "err_n_abs", "err_lnK_abs", "err_flowcurve_logrms", "err_tau_y_signed", "err_n_signed"]
    per_profile = df.groupby(["method", "inputs", "material_id", "profile_id"], as_index=False)[cols].mean()  # over seeds
    per_mat = per_profile.groupby(["method", "inputs", "material_id"], as_index=False).agg(
        **{c: (c, "median") for c in cols}, n_profiles=("profile_id", "nunique"))
    return per_profile, per_mat


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = run()
    df.to_csv(OUT / "experimental_predictions.csv", index=False)
    pp, pm = summarize(df)
    pm.to_csv(OUT / "experimental_summary_by_material.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 200)
    print(pm.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
