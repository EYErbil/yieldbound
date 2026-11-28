"""Zero-shot evaluation on the third laboratory (data set C): Garcia-Blanco et al. (2023), digitized.

python -m src.eval_lab3          (after python -m src.ingest_garciablanco)

Same methods, boxes, checkpoints and priors as data sets A and B (src/eval_experimental.py, src/eval_peixinho.py);
nothing re-trained or re-tuned. Inputs: m = 8 sensors from the axis to the wall, both halves averaged.
Wall shear stress from the measured pressure drop; reference = CHPP rheometer parameters. Also evaluated: the no-slip
network on inputs with the wall velocity subtracted (the intervention of data set A), and, if present, the networks
trained on the wide prior (src/generalization.py).
Outputs results/real_lab3/{predictions,summary,prior_coverage}.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.eval_map import prior_from_config
from src.eval_peixinho import BOX, training_ranges
from src.fit_nls import box_arrays, fit_profile
from src.ingest_garciablanco import sample_sym
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.probe_slip import load_checkpoint

EXP = ROOT / "data" / "experimental"
OUT = ROOT / "results" / "real_lab3"
X8 = np.arange(8) / 7


def _row(p, method, model, inputs, ty, K, n, seed=-1, extra=None):
    d = dict(material_id=p.material_id, profile_id=p.profile_id, method=method, model=model, inputs=inputs, seed=seed,
             tau_w=p.tau_w, tau_y_ref=p.tau_y_ref, K_ref=p.K_ref, n_ref=p.n_ref, tau_y_hat=float(ty), K_hat=float(K),
             n_hat=float(n), source=p.source)
    d.update(extra or {})
    return d


def run():
    prof = pd.read_csv(EXP / "garciablanco2023_profiles.csv")
    idx = pd.read_csv(EXP / "garciablanco2023_profile_index.csv")
    cfgs = {m: load_config(f"configs/conf_{m}.yaml") for m in ("noslip", "slip")}
    rng_tr = training_ranges(cfgs["noslip"])
    wide = {m: sorted((ROOT / "checkpoints").glob(f"gen_wide_{m}_N*")) for m in ("noslip", "slip")}
    rows, flags = [], []
    for _, p in idx.iterrows():
        d = prof[prof.profile_id == p.profile_id]
        u8, _, _ = sample_sym(d, X8)
        kap = np.log(p.K_ref / p.tau_w)
        luc = np.log(u8.max() / p.R_m)
        flags.append(dict(profile_id=p.profile_id, beta_ref=p.tau_y_ref / p.tau_w, n_ref=p.n_ref, kappa_ref=kap,
                          log_uc_over_R=luc,
                          kappa_in_train_range=bool(rng_tr["kappa"][0] <= kap <= rng_tr["kappa"][1]),
                          log_uc_in_train_range=bool(rng_tr["log_uc_over_R"][0] <= luc <= rng_tr["log_uc_over_R"][1])))
        variants = {"m8": u8, "m8, wall velocity subtracted": u8 - u8[-1]}
        for model, cfg in cfgs.items():
            lo, hi = box_arrays(BOX, model)
            r = fit_profile(X8, u8, p.R_m, lo, hi, 3, 2000, derive_rng(20261028, "lab3_nls", p.profile_id, model), model)
            ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
            rows.append(_row(p, f"NLS per-profile ({model})", model, "m8", ty, K, n,
                             extra=dict(phi_hat=r["theta"][3] if model == "slip" else 0.0)))
            r = fit_profile(X8, u8, p.R_m, lo, hi, 3, 2000, derive_rng(20261028, "lab3_map", p.profile_id, model), model,
                            prior=prior_from_config(cfg))
            ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
            rows.append(_row(p, f"MAP-NLS ({model} prior)", model, "m8", ty, K, n,
                             extra=dict(phi_hat=r["theta"][3] if model == "slip" else 0.0)))
            lam_star = json.loads((ROOT / "results" / cfg["name"] / "compute_cost.json").read_text())["lambda_star"]
            nets = [(f"MLP {model}-trained ({'L_param' if lam == 0 else 'L_param + λ L_phys'})", lam,
                     ROOT / "checkpoints" / cfg["name"] / f"mlp_lam{lam:g}_seed{s}.npz", s)
                    for lam in (0.0, lam_star) for s in cfg["training_seeds"]]
            for ck in wide[model]:
                N = int(ck.name.split("_N")[-1])
                nets += [(f"MLP {model}-trained, wide prior N={N}", 1.0, ck / f"mlp_seed{s}.npz", s) for s in (0, 1, 2)]
            for name, lam, path, seed in nets:
                net, std, _ = load_checkpoint(path)
                for inputs, u in variants.items():
                    if inputs != "m8" and not (model == "noslip" and "wide" not in name and lam == lam_star):
                        continue
                    X, _, _ = features(X8, u[None, :], np.array([p.R_m]))
                    th, _ = net.forward(std(X))
                    ty, K, n = ph.physical_from_theta(th[0, 0], th[0, 1], th[0, 2], p.tau_w)
                    rows.append(_row(p, name, model, inputs, ty, K, n, seed=seed,
                                     extra=dict(lam=lam, phi_hat=th[0, 3] if th.shape[1] > 3 else 0.0)))
    df = pd.DataFrame(rows)
    df["err_tau_y_rel"] = np.abs(df.tau_y_hat - df.tau_y_ref) / df.tau_y_ref
    df["err_n_abs"] = np.abs(df.n_hat - df.n_ref)
    df["err_lnK_abs"] = np.abs(np.log(df.K_hat / df.K_ref))
    df["err_flowcurve_logrms"] = flow_curve_log_rms(df.tau_y_hat, df.K_hat, df.n_hat, df.tau_y_ref, df.K_ref, df.n_ref,
                                                    df.tau_w)
    return df, pd.DataFrame(flags)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df, flags = run()
    df.to_csv(OUT / "predictions.csv", index=False)
    flags.to_csv(OUT / "prior_coverage.csv", index=False)
    per_profile = df.groupby(["method", "inputs", "material_id", "profile_id"], as_index=False).err_flowcurve_logrms.mean()
    summ = per_profile.groupby(["method", "inputs", "material_id"], as_index=False).agg(
        median=("err_flowcurve_logrms", "median"), lo=("err_flowcurve_logrms", "min"), hi=("err_flowcurve_logrms", "max"),
        n_profiles=("profile_id", "nunique"))
    summ.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(flags.round(3).to_string(index=False))
    print(summ.pivot_table(index=["method", "inputs"], columns="material_id", values="median").round(3).to_string())


if __name__ == "__main__":
    main()
