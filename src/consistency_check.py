"""A label-free reliability check for amortized estimates: does the predicted rheology reproduce the measured profile?

python -m src.consistency_check

A network maps sensor readings u_i to parameters theta_hat in microseconds, but it always returns an answer, even for
inputs unlike its training data. The check costs one forward-model evaluation: compute the profile implied by
theta_hat at the sensor radii and its relative misfit to the measured readings,
    r = RMS_i( u_i - u(x_i; theta_hat) ) / max_i |u_i| .
No rheometer data are used. The alarm threshold is fixed BEFORE looking at real data, from synthetic validation
profiles only: the 99th percentile of r for the same network on in-distribution inputs (m = 8, 1 % noise).
Evaluated on (i) synthetic misspecification (no-slip network on slip-generator test profiles), (ii) the measured
profiles of the three data sets. Post-hoc analysis. Outputs: results/consistency/*.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, load_config
from src.data import load_observations
from src.experimental_ingest import sample_at
from src.ingest_peixinho import sample_with_wall
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.models import get_spec
from src.probe_slip import load_checkpoint

EXP = ROOT / "data" / "experimental"
OUT = ROOT / "results" / "consistency"
X8 = np.arange(8) / 7
GENERATOR_OF = {"conf_noslip": "noslip", "conf_slip": "slip"}


def load_nets(name):
    cfg = load_config(f"configs/{name}.yaml")
    lam = json.loads((ROOT / "results" / name / "compute_cost.json").read_text())["lambda_star"]
    return [load_checkpoint(ROOT / "checkpoints" / name / f"mlp_lam{lam:g}_seed{s}.npz")[:2] for s in cfg["training_seeds"]]


def relative_misfit(x, v_obs, theta, model):
    """r = RMS_i(v_i - v(x_i; theta)) / max_i |v_i| for each row; v = u/R, theta in the model's inference coordinates."""
    v_obs = np.atleast_2d(v_obs)
    v_hat, _ = get_spec(model)["fn"](x, np.atleast_2d(theta))
    return np.sqrt(np.mean((v_obs - v_hat) ** 2, axis=1)) / np.max(np.abs(v_obs), axis=1)


def predict_and_residual(nets, model, x, U, R):
    """U: (B, m) sensor velocities [m/s], R: (B,). Returns seed-averaged theta (B, d) and relative misfit r (B,)."""
    X, v_obs, _ = features(x, U, R)
    th = np.mean([net.forward(std(X))[0] for net, std in nets], axis=0)
    return th, relative_misfit(x, v_obs, th, model)


def real_inputs():
    from src.ingest_garciablanco import sample_sym
    rows = []
    for lab, prof_f, idx_f, sampler in (("lab 1", "hadjarab2024_profiles.csv", "hadjarab2024_profile_index.csv",
                                         lambda d: sample_at(d, X8)[0]),
                                        ("lab 2", "peixinho2004_profiles.csv", "peixinho2004_profile_index.csv",
                                         lambda d: sample_with_wall(d, X8)[0]),
                                        ("lab 3", "garciablanco2023_profiles.csv", "garciablanco2023_profile_index.csv",
                                         lambda d: sample_sym(d, X8)[0])):
        prof, idx = pd.read_csv(EXP / prof_f), pd.read_csv(EXP / idx_f)
        for _, p in idx.iterrows():
            rows.append(dict(lab=lab, material_id=p.material_id, profile_id=p.profile_id, R=p.R_m, tau_w=p.tau_w,
                             tau_y=p.tau_y_ref, K=p.K_ref, n=p.n_ref, u=sampler(prof[prof.profile_id == p.profile_id])))
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    nets = {name: load_nets(name) for name in GENERATOR_OF}
    thresholds, syn_rows = {}, []
    for name, model in GENERATOR_OF.items():
        cfg = load_config(f"configs/{name}.yaml")
        val = load_observations(cfg, "val", 8, 0.01)
        _, r_val = predict_and_residual(nets[name], model, val.x, val.u_noisy, val.conds.R.values)
        thresholds[name] = float(np.quantile(r_val, 0.99))
        # synthetic test sets of both generators, scored with this network
        for gen in GENERATOR_OF:
            test = load_observations(load_config(f"configs/{gen}.yaml"), "test", 8, 0.01)
            th, r = predict_and_residual(nets[name], model, test.x, test.u_noisy, test.conds.R.values)
            c = test.conds
            ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], c.tau_w.values)
            err = flow_curve_log_rms(ty, K, n, c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)
            syn_rows.append(pd.DataFrame(dict(network=name, test_generator=gen, residual=r, err=err,
                                              flagged=r > thresholds[name])))
    syn = pd.concat(syn_rows, ignore_index=True)
    syn.to_csv(OUT / "synthetic_residuals.csv", index=False)

    real_rows = []
    for p in real_inputs():
        for name, model in GENERATOR_OF.items():
            th, r = predict_and_residual(nets[name], model, X8, p["u"][None, :], np.array([p["R"]]))
            # error per seed then mean, as in the real-data evaluation; residual from the seed-averaged prediction
            errs = []
            for net, std in nets[name]:
                X, _, _ = features(X8, p["u"][None, :], np.array([p["R"]]))
                t = net.forward(std(X))[0][0]
                ty, K, n = ph.physical_from_theta(*t[:3], p["tau_w"])
                errs.append(float(flow_curve_log_rms(ty, K, n, p["tau_y"], p["K"], p["n"], p["tau_w"])[0]))
            real_rows.append(dict(lab=p["lab"], material_id=p["material_id"], profile_id=p["profile_id"], network=name,
                                  residual=float(r[0]), threshold=thresholds[name], flagged=bool(r[0] > thresholds[name]),
                                  err=float(np.mean(errs))))
    real = pd.DataFrame(real_rows)
    real.to_csv(OUT / "real_residuals.csv", index=False)
    json.dump(thresholds, open(OUT / "thresholds.json", "w"), indent=1)

    pd.set_option("display.width", 200)
    print("thresholds (99th pct of validation misfit):", {k: round(v, 4) for k, v in thresholds.items()})
    s = syn.groupby(["network", "test_generator"]).agg(flag_rate=("flagged", "mean"), median_residual=("residual", "median"),
                                                       median_err=("err", "median")).round(4)
    print(s.to_string())
    # does the flag separate bad from good answers on the misspecified synthetic set?
    mis = syn[(syn.network == "conf_noslip") & (syn.test_generator == "conf_slip")]
    print("no-slip net on slip data: median err flagged / not flagged:",
          round(mis[mis.flagged].err.median(), 4), round(mis[~mis.flagged].err.median(), 4),
          "| share of err>10 % that are flagged:", round(mis[mis.err > 0.1].flagged.mean(), 3))
    print(real.pivot_table(index=["lab", "material_id"], columns="network",
                           values=["flagged", "residual", "err"], aggfunc="mean").round(3).to_string())


if __name__ == "__main__":
    main()
