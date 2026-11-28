"""Causal test of the central claim: is wall slip what breaks the no-slip-trained network on lab 1?

python -m src.slip_removal

If the lab-1 failure is caused by wall slip, then removing the slip from the INPUTS should repair the no-slip
methods. Under the uniform-slip model, slip adds the same velocity u_s everywhere, so u - u(R) is the no-slip profile.
We subtract the wall sensor's own reading (x = 1; the measured wall velocity, no labels involved) from all 8 sensor
values and give the result to the unchanged no-slip methods (same checkpoints and boxes as the main evaluation).
Expected if slip is the cause: no-slip network errors fall from 57-93 % to the level of the slip-aware methods.
Post-hoc analysis. Output: results/real/slip_removal.csv and slip_removal_summary.csv.
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.eval_map import prior_from_config
from src.experimental_ingest import sample_at
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.probe_slip import load_checkpoint

EXP = ROOT / "data" / "experimental"
OUT = ROOT / "results" / "real"
BOX = {"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0], "phi": [0.0, 3.0]}


def main():
    prof = pd.read_csv(EXP / "hadjarab2024_profiles.csv")
    idx = pd.read_csv(EXP / "hadjarab2024_profile_index.csv")
    cfg = load_config("configs/conf_noslip.yaml")
    lam_star = json.loads((ROOT / "results" / "conf_noslip" / "compute_cost.json").read_text())["lambda_star"]
    nets = {lam: [load_checkpoint(ROOT / "checkpoints" / "conf_noslip" / f"mlp_lam{lam:g}_seed{s}.npz")[:2]
                  for s in cfg["training_seeds"]] for lam in (0.0, lam_star)}
    lo, hi = box_arrays(BOX, "noslip")
    prior = prior_from_config(cfg)
    x8 = np.arange(8) / 7
    rows = []
    for _, p in idx.iterrows():
        u8, _ = sample_at(prof[prof.profile_id == p.profile_id], x8)
        for inputs, u in (("as measured", u8), ("wall velocity removed", u8 - u8[-1])):
            base = dict(material_id=p.material_id, profile_id=p.profile_id, inputs=inputs, tau_w=p.tau_w,
                        tau_y=p.tau_y_ref, K=p.K_ref, n=p.n_ref, wall_over_centre=u8[-1] / u8[0])
            for lam, ns in nets.items():
                X, _, _ = features(x8, u[None, :], np.array([p.R_m]))
                name = "network, no-slip trained" + (" + physics loss" if lam > 0 else "")
                for seed, (net, std) in enumerate(ns):  # per seed, aggregated as in eval_experimental (mean of errors)
                    th = net.forward(std(X))[0][0]
                    ty, K, n = ph.physical_from_theta(*th[:3], p.tau_w)
                    rows.append(dict(base, method=name, seed=seed, tau_y_hat=ty, K_hat=K, n_hat=n))
            for name, pr in (("curve fit, no-slip model", None), ("MAP fit, no-slip model", prior)):
                r = fit_profile(x8, u, p.R_m, lo, hi, 3, 2000, derive_rng(28, "slip_removal", p.profile_id, inputs, name),
                                "noslip", prior=pr)
                ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
                rows.append(dict(base, method=name, tau_y_hat=ty, K_hat=K, n_hat=n))
    df = pd.DataFrame(rows)
    df["err_flowcurve_logrms"] = flow_curve_log_rms(df.tau_y_hat, df.K_hat, df.n_hat, df.tau_y, df.K, df.n, df.tau_w)
    df["err_n_signed"] = df.n_hat - df.n
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "slip_removal.csv", index=False)
    per_profile = df.groupby(["method", "inputs", "material_id", "profile_id"], as_index=False).err_flowcurve_logrms.mean()
    s = per_profile.groupby(["method", "inputs", "material_id"], as_index=False).err_flowcurve_logrms.median()
    s = s.pivot_table(index=["method", "inputs"], columns="material_id", values="err_flowcurve_logrms")
    s.to_csv(OUT / "slip_removal_summary.csv")
    pd.set_option("display.width", 200)
    print(s.round(3).to_string())
    print("wall/centre velocity ratio used: ", df.groupby("profile_id").wall_over_centre.first().round(2).describe().round(2).to_dict())


if __name__ == "__main__":
    main()
