"""Robustness checks for the main results (post-hoc unless stated).

python -m src.sensitivity            (needs `python run.py benchmark` and `python run.py experiment` first)

1. phi-prior sensitivity (fixed before the experimental evaluation): slip-aware networks and MAP retrained/refit with the slip prior
   phi ~ U(0, 1) and U(0, 4) instead of U(0, 2) (configs conf_slip_phi1 / conf_slip_phi4); real-data errors, both labs.
2. Digitization noise (Monte Carlo): every real sensor value is perturbed by its digitization uncertainty
   (100 draws); key methods re-run; reports the spread of the per-fluid median flow-curve error.
3. Tail mechanism: MAP with a flat prior on beta (Gaussian prior kept for the other parameters) on the synthetic test
   sets. If MAP's large errors at small plug fractions come from its Gaussian beta prior, they should shrink.
4. Lab 2 without the bulk-velocity correction: P2 evaluated with the caption's printed U.
5. Digitization noise and the yield stress of single profiles (python -m src.sensitivity yield;
   post hoc): the least-squares fit with the slip model is repeated on 100 perturbed copies of every profile of data
   sets A and B: with the digitization uncertainty read as a standard deviation, with the wall reading also varied
   by 20 %, and with the uncertainty read as a bound (uniform draws).
Outputs: results/sensitivity/*.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.eval_map import prior_from_config
from src.experimental_ingest import sample_at
from src.fit_nls import box_arrays, fit_profile
from src.ingest_peixinho import sample_with_wall, tau_w_from_U
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.probe_slip import load_checkpoint
from src.train_synthetic import run as train_run

EXP = ROOT / "data" / "experimental"
OUT = ROOT / "results" / "sensitivity"
X8 = np.arange(8) / 7


def real_profiles():
    """Both labs as a list of dicts with the 8-sensor inputs, their digitization uncertainty and labels."""
    out = []
    p1, i1 = pd.read_csv(EXP / "hadjarab2024_profiles.csv"), pd.read_csv(EXP / "hadjarab2024_profile_index.csv")
    for _, p in i1.iterrows():
        u, e = sample_at(p1[p1.profile_id == p.profile_id], X8)
        out.append(dict(lab="lab 1", material_id=p.material_id, profile_id=p.profile_id, R=p.R_m, tau_w=p.tau_w,
                        ref=(p.tau_y_ref, p.K_ref, p.n_ref), u=u, unc=e))
    p2, i2 = pd.read_csv(EXP / "peixinho2004_profiles.csv"), pd.read_csv(EXP / "peixinho2004_profile_index.csv")
    for _, p in i2.iterrows():
        d = p2[p2.profile_id == p.profile_id]
        u, ext = sample_with_wall(d, X8)
        s = d.sort_values("x")
        e = np.interp(X8, s.x.values, s.u_unc_digitization.values)
        e[ext] = np.maximum(e[ext], 0.02 * u[0])  # extrapolated wall sensor: at least 2 % of centreline
        out.append(dict(lab="lab 2", material_id=p.material_id, profile_id=p.profile_id, R=p.R_m, tau_w=p.tau_w,
                        ref=(p.tau_y_ref, p.K_ref, p.n_ref), u=u, unc=e))
    return out


def _err(th, prof):
    ty, K, n = ph.physical_from_theta(*np.asarray(th)[:3], prof["tau_w"])
    return float(flow_curve_log_rms(np.array([ty]), np.array([K]), np.array([n]), np.array([prof["ref"][0]]),
                                    np.array([prof["ref"][1]]), np.array([prof["ref"][2]]), np.array([prof["tau_w"]]))[0])


def methods(cfg_name):
    """Callables u -> theta for the slip-aware methods of one config (networks lambda* per seed, MAP, NLS)."""
    cfg = load_config(f"configs/{cfg_name}.yaml")
    model = cfg.get("model", "noslip")
    lo, hi = box_arrays(cfg["theta_box"], model)
    prior = prior_from_config(cfg)
    lam = 1.0
    nets = [load_checkpoint(ROOT / "checkpoints" / cfg_name / f"mlp_lam{lam:g}_seed{s}.npz")[:2] for s in cfg["training_seeds"]]

    def net_fn(u, R, seed):
        X, _, _ = features(X8, u[None, :], np.array([R]))
        return nets[seed][0].forward(nets[seed][1](X))[0][0]

    def map_fn(u, R, key):
        return fit_profile(X8, u, R, lo, hi, 1, 2000, derive_rng(29, "sens_map", key), model, prior=prior)["theta"]

    def nls_fn(u, R, key):
        return fit_profile(X8, u, R, lo, hi, 3, 2000, derive_rng(29, "sens_nls", key), model)["theta"]
    return cfg, net_fn, map_fn, nls_fn


def phi_prior_sensitivity():
    rows = []
    profs = real_profiles()
    for name in ("conf_slip_phi1", "conf_slip", "conf_slip_phi4"):
        cfg = load_config(f"configs/{name}.yaml")
        if not (ROOT / "checkpoints" / name / "mlp_lam1_seed2.npz").exists():
            train_run(cfg, [1.0], cfg["training_seeds"], m=8, noise=0.01)
        cfg, net_fn, map_fn, _ = methods(name)
        phi_hi = cfg["prior"]["phi"]["high"]
        for pr in profs:
            e = _err(np.mean([net_fn(pr["u"], pr["R"], s) for s in range(len(cfg["training_seeds"]))], axis=0), pr)
            rows.append(dict(prior=f"phi ~ U(0, {phi_hi:g})", method="network trained with slip (λ = 1)", **_meta(pr), err=e))
            rows.append(dict(prior=f"phi ~ U(0, {phi_hi:g})", method="MAP fit, slip model", **_meta(pr),
                             err=_err(map_fn(pr["u"], pr["R"], (name, pr["profile_id"])), pr)))
    return pd.DataFrame(rows)


def _meta(pr):
    return dict(lab=pr["lab"], material_id=pr["material_id"], profile_id=pr["profile_id"])


def digitization_mc(n_draws=100):
    profs = real_profiles()
    _, net_s, map_s, nls_s = methods("conf_slip")
    _, net_n, map_n, _ = methods("conf_noslip")
    nets = {"network trained without slip": net_n, "network trained with slip": net_s}  # three copies averaged in theta
    fits = {"MAP fit, no-slip model": map_n, "MAP fit, slip model": map_s, "curve fit, slip model": nls_s}
    rows = []
    for pr in profs:
        rng = derive_rng(30, "digitization_mc", pr["profile_id"])
        for d in range(n_draws):
            u = pr["u"] + rng.normal(0.0, pr["unc"])
            for meth, f in nets.items():
                rows.append(dict(**_meta(pr), draw=d, method=meth, err=_err(np.mean([f(u, pr["R"], s) for s in range(3)], axis=0), pr)))
            for meth, f in fits.items():
                rows.append(dict(**_meta(pr), draw=d, method=meth, err=_err(f(u, pr["R"], (pr["profile_id"], meth, d)), pr)))
    df = pd.DataFrame(rows)
    per_mat = df.groupby(["method", "lab", "material_id", "draw"], as_index=False).err.median()
    summ = per_mat.groupby(["method", "lab", "material_id"]).err.agg(
        median="median", p05=lambda s: s.quantile(0.05), p95=lambda s: s.quantile(0.95)).reset_index()
    return df, summ


def digitization_mc_yield(n_draws=100, wall_factor=0.0, shape="normal"):
    """How much of the scatter of the single-profile least-squares yield stress can the digitization explain?

    Every sensor value is perturbed by its digitization uncertainty, as in digitization_mc(), and the least-squares fit
    with the slip model is repeated. With wall_factor > 0 the wall reading is in addition multiplied by a factor drawn
    uniformly in 1 +/- wall_factor (the last bins of some profiles of data set A differ by a fifth of the wall value).
    shape "normal" reads the digitization uncertainty as a standard deviation, as digitization_mc() does; "uniform"
    reads it as a bound and draws uniformly within it (standard deviation smaller by sqrt(3)). The uncertainty of
    data set A is half the width of the traced colour band combined with half a pixel, so the truth lies between.
    Returns one row per profile and draw; draw -1 is the profile as digitized."""
    cfg, _, _, nls_s = methods("conf_slip")
    lo, hi = box_arrays(cfg["theta_box"], cfg.get("model", "noslip"))
    rows = []
    for pr in real_profiles():
        rng = derive_rng(32, "digitization_mc_yield", pr["profile_id"], f"{wall_factor:g}", *(() if shape == "normal" else (shape,)))
        for d in range(-1, n_draws):
            u = pr["u"].copy()
            if d >= 0:
                u = u + (rng.normal(0.0, pr["unc"]) if shape == "normal" else rng.uniform(-pr["unc"], pr["unc"]))
                if wall_factor > 0:
                    u[-1] = u[-1] * rng.uniform(1.0 - wall_factor, 1.0 + wall_factor)
            th = np.asarray(nls_s(u, pr["R"], (pr["profile_id"], "yield", d)))
            ty, K, n = ph.physical_from_theta(*th[:3], pr["tau_w"])
            edge = bool(np.any(np.isclose(th, lo[:len(th)], atol=1e-6) | np.isclose(th, hi[:len(th)], atol=1e-6)))
            rows.append(dict(**_meta(pr), draw=d, tau_y_hat=float(ty), ratio=float(ty) / pr["ref"][0], n_hat=float(n),
                             phi_hat=float(th[3]), on_bound=edge, err=_err(th, pr)))
    return pd.DataFrame(rows)


def yield_summary(df):
    """Per profile: the estimate as digitized and the 5th to 95th percentile over the draws. Per fluid: the scatter
    between profiles as digitized against the scatter that the perturbation gives to one profile."""
    base = df[df.draw < 0].set_index("profile_id")
    mc = df[df.draw >= 0]
    per = mc.groupby(["lab", "material_id", "profile_id"]).ratio.agg(
        p05=lambda v: v.quantile(0.05), median="median", p95=lambda v: v.quantile(0.95), sd="std").reset_index()
    per["as_digitized"] = per.profile_id.map(base.ratio)
    per["zero_share"] = per.profile_id.map(mc.groupby("profile_id").ratio.apply(lambda v: float((v < 0.005).mean())))
    rows = []
    for f, g in per.groupby("material_id"):
        if len(g) < 2:
            continue
        d = mc[mc.material_id == f].pivot(index="draw", columns="profile_id", values="ratio")
        rng_draw = d.max(axis=1) - d.min(axis=1)                    # range between the profiles of the fluid, per draw
        rows.append(dict(material_id=f, profiles=len(g), range_as_digitized=float(g.as_digitized.max() - g.as_digitized.min()),
                         sd_between_profiles=float(g.as_digitized.std(ddof=1)), sd_from_digitization=float(np.sqrt((g.sd ** 2).mean())),
                         width90_median=float((g.p95 - g.p05).median()), width90_max=float((g.p95 - g.p05).max()),
                         range_p05=float(rng_draw.quantile(0.05)), range_median=float(rng_draw.median()),
                         range_p95=float(rng_draw.quantile(0.95))))
    return per, pd.DataFrame(rows)


def map_flat_beta():
    rows = []
    for name in ("conf_noslip", "conf_slip"):
        cfg = load_config(f"configs/{name}.yaml")
        model = cfg.get("model", "noslip")
        lo, hi = box_arrays(cfg["theta_box"], model)
        prior = prior_from_config(cfg)
        flat = dict(prior, sd=np.r_[1e6, prior["sd"][1:]])  # beta: flat inside the box; others unchanged
        obs = load_observations(cfg, "test", 8, 0.01)
        for i, row in obs.conds.iterrows():
            for lab, pr in (("MAP, Gaussian prior on all parameters", prior), ("MAP, flat prior on beta", flat)):
                th = fit_profile(obs.x, obs.u_noisy[i], row.R, lo, hi, 1, 2000, derive_rng(31, "flatbeta", row.condition_id),
                                 model, prior=pr)["theta"]
                ty, K, n = ph.physical_from_theta(*th[:3], row.tau_w)
                rows.append(dict(generator=name, condition_id=row.condition_id, beta=row.beta, method=lab, tau_y_hat=ty,
                                 K_hat=K, n_hat=n, tau_y=row.tau_y, K=row.K, n=row.n, tau_w=row.tau_w))
    df = pd.DataFrame(rows)
    df["err"] = flow_curve_log_rms(df.tau_y_hat, df.K_hat, df.n_hat, df.tau_y, df.K, df.n, df.tau_w)
    df["small_plug"] = df.beta < 0.15
    summ = df.groupby(["generator", "method"]).apply(lambda g: pd.Series(dict(
        median=g.err.median(), share_over_10pct=(g.err > 0.1).mean(), p99=g.err.quantile(0.99),
        median_small_plug=g[g.small_plug].err.median(), median_large_plug=g[~g.small_plug].err.median())),
        include_groups=False).reset_index()
    return df, summ


def lab2_uncorrected():
    idx = pd.read_csv(EXP / "peixinho2004_profile_index.csv")
    prof = pd.read_csv(EXP / "peixinho2004_profiles.csv")
    _, net_s, map_s, nls_s = methods("conf_slip")
    _, net_n, map_n, _ = methods("conf_noslip")
    rows = []
    for _, p in idx[idx.material_id == "P2"].iterrows():
        d = prof[prof.profile_id == p.profile_id].copy()
        for variant, U in (("corrected U (main analysis)", p.U_used), ("caption U, uncorrected", p.U_caption)):
            d["u_m_per_s"] = d.u_over_U * U
            u, _ = sample_with_wall(d, X8)
            tw = tau_w_from_U(p.tau_y_ref, p.K_ref, p.n_ref, U)
            pr = dict(tau_w=tw, ref=(p.tau_y_ref, p.K_ref, p.n_ref))
            errs = {"network trained without slip": _err(np.mean([net_n(u, p.R_m, s) for s in range(3)], axis=0), pr),
                    "network trained with slip": _err(np.mean([net_s(u, p.R_m, s) for s in range(3)], axis=0), pr),
                    "MAP fit, slip model": _err(map_s(u, p.R_m, (p.profile_id, variant)), pr),
                    "curve fit, slip model": _err(nls_s(u, p.R_m, (p.profile_id, variant)), pr)}
            for meth, e in errs.items():
                rows.append(dict(profile_id=p.profile_id, variant=variant, method=meth, tau_w=tw, err=e))
    return pd.DataFrame(rows)


def main_yield():
    """python -m src.sensitivity yield [wall20|uniform] : the digitization check of the single-profile yield stresses."""
    import sys
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    only = sys.argv[2:]
    for tag, wf, shape in (("", 0.0, "normal"), ("_wall20", 0.2, "normal"), ("_uniform", 0.0, "uniform")):
        if only and tag.lstrip("_") not in only:
            continue
        df = digitization_mc_yield(wall_factor=wf, shape=shape)
        per, by = yield_summary(df)
        df.to_csv(OUT / f"digitization_mc_yield{tag}_per_draw.csv.gz", index=False)
        per.to_csv(OUT / f"digitization_mc_yield{tag}_per_profile.csv", index=False)
        by.to_csv(OUT / f"digitization_mc_yield{tag}_by_fluid.csv", index=False)
        print(f"\n[5{tag}] yield stress over the rheometer value under digitization noise, per profile\n", per.round(3).to_string(index=False))
        print("\nper fluid\n", by.round(3).to_string(index=False))
    print(json.dumps({"done": True}))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 220)
    phi = phi_prior_sensitivity()
    phi.to_csv(OUT / "phi_prior_per_profile.csv", index=False)
    s = phi.groupby(["prior", "method", "material_id"]).err.median().unstack("material_id")
    s.to_csv(OUT / "phi_prior_summary.csv")
    print("\n[1] phi prior sensitivity (median flow-curve error per fluid)\n", s.round(3).to_string())
    flat, fs = map_flat_beta()
    flat.to_csv(OUT / "map_flat_beta_per_case.csv", index=False)
    fs.to_csv(OUT / "map_flat_beta_summary.csv", index=False)
    print("\n[3] MAP flat beta prior\n", fs.round(4).to_string(index=False))
    l2 = lab2_uncorrected()
    l2.to_csv(OUT / "lab2_uncorrected_U.csv", index=False)
    print("\n[4] lab 2, P2 with caption U\n", l2.pivot_table(index="method", columns="variant", values="err",
                                                           aggfunc="median").round(3).to_string())
    mc, ms = digitization_mc()
    mc.to_csv(OUT / "digitization_mc_per_draw.csv.gz", index=False)
    ms.to_csv(OUT / "digitization_mc_summary.csv", index=False)
    print("\n[2] digitization Monte Carlo (median and 5-95 % range of per-fluid median error)\n", ms.round(3).to_string(index=False))
    print(json.dumps({"done": True}))


if __name__ == "__main__":
    import sys
    main_yield() if sys.argv[1:2] == ["yield"] else main()
