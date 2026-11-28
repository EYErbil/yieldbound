"""Zero-shot evaluation on the second laboratory: digitized Peixinho (2004) thesis profiles.

python -m src.eval_peixinho

Same methods, boxes, checkpoints and priors as src/eval_experimental.py (nothing re-trained or re-tuned).
Differences forced by the source (see src/ingest_peixinho.py):
  * no pressure drop is reported, so the wall stress used for SCORING is the rheometer-implied one;
    every method still sees only (r/R, u) and R. Errors therefore measure the part of the flow curve that
    the velocity profile can identify (shape and magnitude in units of the wall stress).
  * the digitized profiles stop at r = 0.95-0.98 R; the m-sensor layouts include the wall (x = 1), whose
    value is a linear extrapolation of the outermost points (clipped at 0). 'dense' NLS uses no extrapolation.
  * joint per-fluid NLS is not run: without pressure drops the common stress scale is not identifiable.
Out-of-prior flags: the networks were trained on the original prior (Hadj Arab-like conditions). Profiles
whose kappa or log(u_c/R) fall outside the training range are flagged; network results there are extrapolation.
Outputs: results/real_lab2/peixinho_predictions.csv, results/real_lab2/peixinho_summary.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.eval_map import prior_from_config
from src.fit_nls import box_arrays, fit_profile
from src.ingest_peixinho import dense_half_profile, sample_with_wall
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.probe_slip import load_checkpoint

EXP = ROOT / "data" / "experimental"
OUT = ROOT / "results" / "real_lab2"
BOX = {"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0], "phi": [0.0, 3.0]}  # = conf configs


def _row(p, method, model, inputs, ty, K, n, seed=-1, extra=None):
    d = dict(material_id=p.material_id, profile_id=p.profile_id, method=method, model=model, inputs=inputs, seed=seed,
             tau_w=p.tau_w, tau_y_ref=p.tau_y_ref, K_ref=p.K_ref, n_ref=p.n_ref,
             reference_label_type=p.reference_label_type, tau_y_hat=float(ty), K_hat=float(K), n_hat=float(n),
             source=p.source)
    d.update(extra or {})
    return d


def training_ranges(cfg):
    c = pd.read_csv(ROOT / "data" / "synthetic" / cfg["name"] / "conditions.csv")
    t = c[c.split == "train"]
    return dict(kappa=(t.kappa.min(), t.kappa.max()), log_uc_over_R=(np.log(t.u_center / t.R).min(),
                                                                    np.log(t.u_center / t.R).max()))


def run():
    prof = pd.read_csv(EXP / "peixinho2004_profiles.csv")
    idx = pd.read_csv(EXP / "peixinho2004_profile_index.csv")
    cfgs = {m: load_config(f"configs/conf_{m}.yaml") for m in ("noslip", "slip")}
    rng_tr = training_ranges(cfgs["noslip"])
    rows, flags = [], []
    for _, p in idx.iterrows():
        d = prof[prof.profile_id == p.profile_id]
        kap = np.log(p.K_ref / p.tau_w)
        luc = np.log(d.u_m_per_s.max() / p.R_m)
        flags.append(dict(profile_id=p.profile_id, beta_ref=p.tau_y_ref / p.tau_w, n_ref=p.n_ref, kappa_ref=kap,
                          log_uc_over_R=luc,
                          kappa_in_train_range=bool(rng_tr["kappa"][0] <= kap <= rng_tr["kappa"][1]),
                          log_uc_in_train_range=bool(rng_tr["log_uc_over_R"][0] <= luc <= rng_tr["log_uc_over_R"][1])))
        for model in ("noslip", "slip"):
            lo, hi = box_arrays(BOX, model)
            for inputs in ("m8", "m12", "dense"):
                if inputs == "dense":
                    x, u = dense_half_profile(d)
                else:
                    m = int(inputs[1:])
                    x = np.arange(m) / (m - 1)
                    u, _ = sample_with_wall(d, x)
                r = fit_profile(x, u, p.R_m, lo, hi, 3, 2000, derive_rng(20261027, "lab2_nls", p.profile_id, model, inputs),
                                model)
                ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
                rows.append(_row(p, f"NLS per-profile ({model})", model, inputs, ty, K, n,
                                 extra=dict(phi_hat=r["theta"][3] if model == "slip" else 0.0)))
        x8 = np.arange(8) / 7
        u8, _ = sample_with_wall(d, x8)
        for model, cfg in cfgs.items():
            lo, hi = box_arrays(BOX, model)
            r = fit_profile(x8, u8, p.R_m, lo, hi, 3, 2000, derive_rng(20261027, "lab2_map", p.profile_id, model), model,
                            prior=prior_from_config(cfg))
            ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
            rows.append(_row(p, f"MAP-NLS ({model} prior)", model, "m8", ty, K, n,
                             extra=dict(phi_hat=r["theta"][3] if model == "slip" else 0.0)))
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
            cond = pd.read_csv(ROOT / "data" / "synthetic" / cfg["name"] / "conditions.csv")
            mth = cond[cond.split == "train"][["beta", "n", "kappa"]].mean().values
            ty, K, n = ph.physical_from_theta(mth[0], mth[1], mth[2], p.tau_w)
            rows.append(_row(p, f"Prior mean, no data ({model} prior)", model, "none", ty, K, n))
    df = pd.DataFrame(rows)
    df["err_tau_y_rel"] = np.abs(df.tau_y_hat - df.tau_y_ref) / df.tau_y_ref
    df["err_n_abs"] = np.abs(df.n_hat - df.n_ref)
    df["err_n_signed"] = df.n_hat - df.n_ref
    df["err_lnK_abs"] = np.abs(np.log(df.K_hat / df.K_ref))
    df["err_flowcurve_logrms"] = flow_curve_log_rms(df.tau_y_hat, df.K_hat, df.n_hat, df.tau_y_ref, df.K_ref, df.n_ref,
                                                    df.tau_w)
    return df, pd.DataFrame(flags)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, flags = run()
    df.to_csv(OUT / "peixinho_predictions.csv", index=False)
    flags.to_csv(OUT / "peixinho_prior_coverage.csv", index=False)
    cols = ["err_flowcurve_logrms", "err_tau_y_rel", "err_n_abs", "err_lnK_abs", "err_n_signed", "phi_hat"]
    per_profile = df.groupby(["method", "inputs", "material_id", "profile_id"], as_index=False)[cols].mean()
    summ = per_profile.groupby(["method", "inputs"], as_index=False).agg(
        **{c: (c, "median") for c in cols}, n_profiles=("profile_id", "nunique"))
    summ.to_csv(OUT / "peixinho_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(flags.round(3).to_string(index=False))
    print(summ.sort_values("err_flowcurve_logrms").round(3).to_string(index=False))
    print(per_profile.pivot_table(index=["method", "inputs"], columns="profile_id",
                                  values="err_flowcurve_logrms").round(3).to_string())


if __name__ == "__main__":
    main()
