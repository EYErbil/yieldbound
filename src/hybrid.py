"""Where do the networks earn their place?  Speed, and network-initialized curve fitting.

python -m src.hybrid

Question: the networks are not more accurate than MAP curve fitting. Are they useful as a
fast first guess? Compared on the same synthetic test profiles (conf_noslip / conf_slip, m = 8, 1 % noise):
  * network (lambda*, 3 seeds averaged)            - one forward pass
  * MAP-NLS, 3 starts (box centre + 2 random)      - the accuracy reference
  * MAP-NLS, 1 start at the box centre             - same cost as below, no network
  * MAP-NLS, 1 start at the network prediction     - "hybrid": network guess, then physics refinement
  * NLS (no prior), 1 start at the network prediction
Also on the real profiles of both laboratories (Hadj Arab 2024; Peixinho 2004) with the slip models.
Reports accuracy (flow-curve error), cost (wall time and function evaluations per profile) and the share of
profiles where the fit is clearly off (flow-curve error > 10 %).
Outputs: results/hybrid/hybrid_synthetic.csv, results/hybrid/hybrid_summary.csv, results/hybrid/hybrid_real.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.eval_map import prior_from_config
from src.evaluate import bootstrap_ci
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.models import theta_columns
from src.probe_slip import load_checkpoint

OUT = ROOT / "results" / "hybrid"


def _err(df):
    df["err_flowcurve_logrms"] = flow_curve_log_rms(df.tau_y_hat, df.K_hat, df.n_hat, df.tau_y, df.K, df.n, df.tau_w)
    return df


def synthetic(name):
    cfg = load_config(f"configs/{name}.yaml")
    model = cfg.get("model", "noslip")
    lo, hi = box_arrays(cfg["theta_box"], model)
    prior = prior_from_config(cfg)
    lam_star = json.loads((ROOT / "results" / name / "compute_cost.json").read_text())["lambda_star"]
    mp = pd.read_csv(ROOT / "results" / name / "mlp_predictions_all.csv")
    mp = mp[(mp.split == "test") & (mp.m == 8) & (mp.lam == lam_star)]
    cols = [c + "_hat" for c in theta_columns(model)]
    net_th = mp.groupby("condition_id")[cols].mean()  # seed-averaged in theta space (as in the grid)
    obs = load_observations(cfg, "test", 8, 0.01)
    rows = []
    for i, row in obs.conds.iterrows():
        th_net = net_th.loc[row.condition_id].values
        base = dict(condition_id=row.condition_id, tau_y=row.tau_y, K=row.K, n=row.n, tau_w=row.tau_w)
        ty, K, n = ph.physical_from_theta(*th_net[:3], row.tau_w)
        rows.append(dict(base, method="network (λ*)", tau_y_hat=ty, K_hat=K, n_hat=n, time_ms=np.nan, nfev=0))
        rng = lambda tag: derive_rng(cfg["seed"], "hybrid", tag, row.condition_id)
        variants = [("MAP-NLS, 3 starts", dict(n_starts=3, prior=prior)),
                    ("MAP-NLS, 1 start (box centre)", dict(n_starts=1, prior=prior)),
                    ("MAP-NLS, 1 start (network guess)", dict(n_starts=1, prior=prior, init=th_net)),
                    ("NLS, 1 start (network guess)", dict(n_starts=1, prior=None, init=th_net))]
        for meth, kw in variants:
            r = fit_profile(obs.x, obs.u_noisy[i], row.R, lo, hi, kw["n_starts"], cfg["nls"]["max_nfev"], rng(meth),
                            model, prior=kw["prior"], init=kw.get("init"))
            ty, K, n = ph.physical_from_theta(*r["theta"][:3], row.tau_w)
            rows.append(dict(base, method=meth, tau_y_hat=ty, K_hat=K, n_hat=n, time_ms=1e3 * r["time_s"], nfev=r["nfev"]))
    df = _err(pd.DataFrame(rows))
    df["generator"] = name
    return df


def summarize(df):
    out = []
    for (gen, meth), g in df.groupby(["generator", "method"]):
        med, lo, hi = bootstrap_ci(g.err_flowcurve_logrms.values, rng=derive_rng(1, "hyb", gen, meth))
        out.append(dict(generator=gen, method=meth, flowcurve_median=med, ci_lo=lo, ci_hi=hi,
                        share_over_10pct=float((g.err_flowcurve_logrms > 0.10).mean()),
                        p95=float(np.quantile(g.err_flowcurve_logrms, 0.95)),
                        time_ms_median=float(g.time_ms.median()), nfev_median=float(g.nfev.median()), n=len(g)))
    return pd.DataFrame(out)


def real():
    """Hybrid on both laboratories with the slip model (the model that fits real data). Same inputs as eval_*."""
    from src.experimental_ingest import sample_at
    from src.ingest_peixinho import sample_with_wall
    exp = ROOT / "data" / "experimental"
    cfg = load_config("configs/conf_slip.yaml")
    lo, hi = box_arrays({"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0], "phi": [0.0, 3.0]}, "slip")
    prior = prior_from_config(cfg)
    lam_star = json.loads((ROOT / "results" / "conf_slip" / "compute_cost.json").read_text())["lambda_star"]
    nets = [load_checkpoint(ROOT / "checkpoints" / "conf_slip" / f"mlp_lam{lam_star:g}_seed{s}.npz")[:2]
            for s in cfg["training_seeds"]]
    sets = [("lab 1 (Hadj Arab 2024)", pd.read_csv(exp / "hadjarab2024_profiles.csv"),
             pd.read_csv(exp / "hadjarab2024_profile_index.csv"), lambda d, x: sample_at(d, x)[0]),
            ("lab 2 (Peixinho 2004)", pd.read_csv(exp / "peixinho2004_profiles.csv"),
             pd.read_csv(exp / "peixinho2004_profile_index.csv"), lambda d, x: sample_with_wall(d, x)[0])]
    x8 = np.arange(8) / 7
    rows = []
    for lab, prof, idx, sampler in sets:
        for _, p in idx.iterrows():
            u8 = sampler(prof[prof.profile_id == p.profile_id], x8)
            X, _, _ = features(x8, u8[None, :], np.array([p.R_m]))
            th_net = np.mean([net.forward(std(X))[0][0] for net, std in nets], axis=0)
            base = dict(lab=lab, material_id=p.material_id, profile_id=p.profile_id, tau_y=p.tau_y_ref, K=p.K_ref,
                        n=p.n_ref, tau_w=p.tau_w)
            ty, K, n = ph.physical_from_theta(*th_net[:3], p.tau_w)
            rows.append(dict(base, method="network (λ*)", tau_y_hat=ty, K_hat=K, n_hat=n, time_ms=np.nan))
            for meth, kw in [("MAP-NLS, 3 starts", dict(n_starts=3)), ("MAP-NLS, 1 start (network guess)",
                                                                       dict(n_starts=1, init=th_net))]:
                r = fit_profile(x8, u8, p.R_m, lo, hi, kw["n_starts"], 2000, derive_rng(5, "hybrid_real", p.profile_id, meth),
                                "slip", prior=prior, init=kw.get("init"))
                ty, K, n = ph.physical_from_theta(*r["theta"][:3], p.tau_w)
                rows.append(dict(base, method=meth, tau_y_hat=ty, K_hat=K, n_hat=n, time_ms=1e3 * r["time_s"]))
    return _err(pd.DataFrame(rows))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    syn = pd.concat([synthetic("conf_noslip"), synthetic("conf_slip")], ignore_index=True)
    syn.to_csv(OUT / "hybrid_synthetic.csv", index=False)
    s = summarize(syn)
    s.to_csv(OUT / "hybrid_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))
    re = real()
    re.to_csv(OUT / "hybrid_real.csv", index=False)
    print(re.groupby(["lab", "method"]).agg(flowcurve_median=("err_flowcurve_logrms", "median"),
                                           time_ms=("time_ms", "median")).round(4).to_string())


if __name__ == "__main__":
    main()
