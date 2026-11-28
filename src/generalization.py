"""Generalization: simulation budget, wide training prior, profiles outside the training range (post hoc).

python -m src.generalization budget   # network error vs number of training simulations, on the Table 2 test sets
python -m src.generalization budget_lam0     # the same without the physics loss (lambda = 0), same pools and seeds
python -m src.generalization physics_ci      # paired bootstrap, physics loss minus data-only, per budget
python -m src.generalization wide     # networks trained on a wide prior; narrow vs wide network, LS and MAP on a
                                      # wide test set, split by whether each profile lies inside the narrow prior

All networks use the paper's architecture, physics loss (lambda* = 1), optimizer and early stopping on the original
validation set (m = 8, 1 % noise), three seeds, outputs averaged in theta. New training profiles are fresh draws from
the stated prior with the generator's filters and noise model, on RNG streams not used anywhere else.

Outputs: results/generalization/{budget_per_case,budget_summary,wide_per_case,wide_summary,wide_meta}.csv and
checkpoints/gen_wide_<model>_N<N>/.
"""
import argparse
import copy
import json
import time

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.bayes_agreement import flow_curve_distance
from src.data import ObsSet, load_observations
from src.eval_map import prior_from_config
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.models import theta_columns
from src.probe_slip import load_checkpoint
from src.sample_synthetic import _draw
from src.sensor_sampling import observe
from src.train_synthetic import save_checkpoint, train_one

OUT = ROOT / "results" / "generalization"
X8 = np.arange(8) / 7
NOISE = 0.01
BUDGETS = [250, 500, 1000, 2500, 5000, 10000, 25000, 50000]
SEEDS = [0, 1, 2]

# Wide prior: every range of the original prior widened; velocity filter widened to u_c/R = 0.013-670 1/s.
WIDE_PRIOR = {
    "tau_y": {"dist": "loguniform", "low": 0.1, "high": 20.0},
    "K": {"dist": "loguniform", "low": 0.05, "high": 20.0},
    "n": {"dist": "uniform", "low": 0.2, "high": 1.0},
    "beta": {"dist": "uniform", "low": 0.02, "high": 0.9},
}
WIDE_PHI = {"dist": "uniform", "low": 0.0, "high": 3.0}
WIDE_U = [1e-4, 5.0]
WIDE_BOX = {"beta": [0.0, 0.95], "n": [0.1, 1.3], "kappa": [-12.0, 6.0], "phi": [0.0, 4.0]}
N_WIDE = [2500, 20000]
N_WIDE_TEST = 2000


def draw_conditions(cfg, n_target, rng, prefix, prior=None, u_range=None, phi=None):
    """Fresh conditions from a prior with the generator's laminar and measurability filters."""
    prior = prior or cfg["prior"]
    R, rho = cfg["geometry"]["R"], cfg["fluid"]["rho"]
    lo, hi = u_range or cfg["fluid"]["u_center_range"]
    phi_spec = phi if phi is not None else cfg["prior"].get("phi")
    out = []
    n_kept = 0
    while n_kept < n_target:
        b = min(4 * (n_target - n_kept) + 1000, 400_000)
        ty, K = _draw(prior["tau_y"], rng, b), _draw(prior["K"], rng, b)
        n, beta = _draw(prior["n"], rng, b), _draw(prior["beta"], rng, b)
        ph_ = _draw(phi_spec, rng, b) if phi_spec else np.zeros(b)
        tw = ty / beta
        G = ph.pressure_gradient_from_wall_stress(tw, R)
        uc_ns = ph.hb_velocity(0.0, ty, K, n, R, G)
        U = ph.hb_bulk_velocity(ty, K, n, R, G) + ph_ * uc_ns
        uc = uc_ns * (1.0 + ph_)
        ok = (ph.reynolds_metzner_reed(U, tw, rho) <= cfg["fluid"]["Re_MR_max"]) & (uc >= lo) & (uc <= hi)
        d = pd.DataFrame(dict(tau_y=ty[ok], K=K[ok], n=n[ok], beta=beta[ok], phi=ph_[ok], tau_w=tw[ok], G=G[ok],
                              u_center=uc[ok], U_bulk=U[ok]))
        out.append(d)
        n_kept += len(d)
    df = pd.concat(out, ignore_index=True).iloc[:n_target].reset_index(drop=True)
    df["kappa"] = np.log(df.K / df.tau_w)
    df["R"] = R
    df.insert(0, "condition_id", [f"{prefix}_{i:06d}" for i in range(len(df))])
    df.insert(1, "material_id", df.condition_id)
    return df


def make_obs(cfg, conds, tag):
    clean, noisy = observe(conds, X8, NOISE, cfg["seed"], tag=tag, model=cfg.get("model", "noslip"))
    return ObsSet(conds=conds, x=X8, u_noisy=noisy, u_clean=clean, m=8, noise=NOISE)


def subset(obs, n):
    return ObsSet(conds=obs.conds.iloc[:n].reset_index(drop=True), x=obs.x, u_noisy=obs.u_noisy[:n],
                  u_clean=obs.u_clean[:n], m=obs.m, noise=obs.noise)


def predict_theta(nets, obs):
    X, _, _ = features(obs.x, obs.u_noisy, obs.conds.R.values)
    return np.mean([net.forward(std(X))[0] for net, std in nets], axis=0)


def flow_err(th, c):
    ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], c.tau_w.values)
    return flow_curve_log_rms(ty, K, n, c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)


def summarize(e):
    e = np.asarray(e)
    return dict(median=float(np.median(e)), rms=float(np.sqrt(np.mean(e ** 2))), share_gt_10pct=float(np.mean(e > 0.1)),
                n=len(e))


# ---------------------------------------------------------------------------------------------------------------
def budget(lam=1.0, names=("conf_noslip", "conf_slip")):
    """lam = 1: the paper's networks (files budget_*). lam = 0: data-only control on the same training pools, seeds and
    validation sets (files budget_lam0_*), which shows at which budgets the physics loss helps.
    The network estimates are stored (budget*_theta_<generator>.npz) so that their distance from the posterior mean can
    be recomputed without retraining (budget_agreement). With a single generator in names the tables are written to
    part files, which budget_merge joins; this lets the two generators run in parallel."""
    OUT.mkdir(parents=True, exist_ok=True)
    suffix = "" if lam == 1.0 else f"_lam{lam:g}"
    part = "" if len(names) == 2 else f"_part_{names[0]}"
    rows, summ = [], []
    post = pd.read_csv(ROOT / "results" / "bayes_reference" / "posterior_theta.csv")
    for name in names:
        cfg = load_config(f"configs/{name}.yaml")
        model = cfg.get("model", "noslip")
        va = load_observations(cfg, "val", 8, NOISE)
        te = load_observations(cfg, "test", 8, NOISE)
        pool = make_obs(cfg, draw_conditions(cfg, max(BUDGETS), derive_rng(cfg["seed"], "budget_pool"), f"bud{name}"),
                        "budget_obs")
        p = post[post.generator == name].set_index("condition_id").loc[te.conds.condition_id]
        pm = p[["pm_beta", "pm_n", "pm_kappa"]].values
        sd = p[["sd_beta", "sd_n", "sd_kappa"]].values
        thetas = {}
        for N in BUDGETS:
            nets, t0 = [], time.perf_counter()
            for seed in SEEDS:
                net, std, _, meta, _ = train_one(cfg, lam, seed, tr=subset(pool, N), va=va)
                nets.append((net, std))
            th = predict_theta(nets, te)
            thetas[f"N{N}"] = th
            np.savez_compressed(OUT / f"budget{suffix}_theta_{name}.npz",
                                ids=np.array([str(v) for v in te.conds.condition_id.values], dtype="U40"),
                                **thetas)
            err = flow_err(th, te.conds)
            z = np.abs(th[:, :3] - pm) / sd
            dfc = flow_curve_distance(th[:, :3], pm, te.conds)
            rows.append(pd.DataFrame(dict(generator=name, N=N, condition_id=te.conds.condition_id, err=err,
                                          dist_to_postmean=dfc, zmax=z.max(axis=1))))
            s = summarize(err)
            s.update(generator=name, N=N, median_dist_to_postmean=float(np.median(dfc)),
                     median_zmax=float(np.median(z.max(axis=1))), train_time_s=time.perf_counter() - t0)
            summ.append(s)
            print(f"{name} lam={lam:g} N={N}: median {s['median']:.4f} rms {s['rms']:.4f} >10% {s['share_gt_10pct']:.3f} "
                  f"d_pm {s['median_dist_to_postmean']:.4f} ({s['train_time_s']:.0f} s)", flush=True)
        pd.concat(rows, ignore_index=True).to_csv(OUT / f"budget{suffix}_per_case{part}.csv", index=False)
        pd.DataFrame(summ).to_csv(OUT / f"budget{suffix}_summary{part}.csv", index=False)


def budget_merge(lam=1.0):
    """Join the per-generator part files written by budget(lam, names=(one generator,))."""
    suffix = "" if lam == 1.0 else f"_lam{lam:g}"
    for kind in ("per_case", "summary"):
        parts = [OUT / f"budget{suffix}_{kind}_part_{g}.csv" for g in ("conf_noslip", "conf_slip")]
        pd.concat([pd.read_csv(f) for f in parts], ignore_index=True).to_csv(OUT / f"budget{suffix}_{kind}.csv", index=False)
        for f in parts:
            f.unlink()


def budget_agreement(lam=1.0):
    """Recompute the distance of the stored budget networks from the posterior mean (no retraining)."""
    suffix = "" if lam == 1.0 else f"_lam{lam:g}"
    post = pd.read_csv(ROOT / "results" / "bayes_reference" / "posterior_theta.csv")
    per = pd.read_csv(OUT / f"budget{suffix}_per_case.csv")
    summ = pd.read_csv(OUT / f"budget{suffix}_summary.csv")
    for name in ("conf_noslip", "conf_slip"):
        cfg = load_config(f"configs/{name}.yaml")
        te = load_observations(cfg, "test", 8, NOISE)
        z = np.load(OUT / f"budget{suffix}_theta_{name}.npz", allow_pickle=True)
        assert [str(v) for v in z["ids"]] == [str(v) for v in te.conds.condition_id.values]
        p = post[post.generator == name].set_index("condition_id").loc[te.conds.condition_id]
        pm = p[["pm_beta", "pm_n", "pm_kappa"]].values
        sd = p[["sd_beta", "sd_n", "sd_kappa"]].values
        c = te.conds
        th_true = np.c_[c.beta.values, c.n.values, c.kappa.values]
        cond = pd.read_csv(ROOT / "data" / "synthetic" / name / "conditions.csv")
        sd_tr = cond[cond.split == "train"][["beta", "n", "kappa"]].values.std(0)
        se_pm = np.mean(((pm - th_true) / sd_tr) ** 2, axis=1)     # the smallest achievable mean (Bayes risk)
        idx = derive_rng(20261121, "budget_mse_boot", name).integers(0, len(c), (4000, len(c)))
        for N in BUDGETS:
            th = z[f"N{N}"]
            dfc = flow_curve_distance(th[:, :3], pm, te.conds)
            zmax = (np.abs(th[:, :3] - pm) / sd).max(axis=1)
            se = np.mean(((th[:, :3] - th_true) / sd_tr) ** 2, axis=1)
            ratio = np.array([se[i].mean() / se_pm[i].mean() for i in idx])
            k = (per.generator == name) & (per.N == N)
            assert (per.loc[k, "condition_id"].values == te.conds.condition_id.values).all()
            per.loc[k, "dist_to_postmean"], per.loc[k, "zmax"] = dfc, zmax
            ks = (summ.generator == name) & (summ.N == N)
            summ.loc[ks, "median_dist_to_postmean"] = float(np.median(dfc))
            summ.loc[ks, "p90_dist_to_postmean"] = float(np.quantile(dfc, 0.9))
            summ.loc[ks, "median_zmax"] = float(np.median(zmax))
            summ.loc[ks, "param_mse"] = float(se.mean())
            summ.loc[ks, "param_mse_posterior_mean"] = float(se_pm.mean())
            summ.loc[ks, "param_mse_ratio"] = float(se.mean() / se_pm.mean())
            summ.loc[ks, "param_mse_ratio_lo"] = float(np.percentile(ratio, 2.5))
            summ.loc[ks, "param_mse_ratio_hi"] = float(np.percentile(ratio, 97.5))
    per.to_csv(OUT / f"budget{suffix}_per_case.csv", index=False)
    summ.to_csv(OUT / f"budget{suffix}_summary.csv", index=False)
    print(summ[["generator", "N", "median", "median_dist_to_postmean", "param_mse_ratio", "param_mse_ratio_lo",
                "param_mse_ratio_hi"]].round(4).to_string(index=False))


# ---------------------------------------------------------------------------------------------------------------
def wide_cfg(cfg):
    w = copy.deepcopy(cfg)
    w["name"] = f"gen_wide_{cfg.get('model', 'noslip')}"
    w["prior"] = dict(WIDE_PRIOR, **({"phi": WIDE_PHI} if "phi" in cfg["prior"] else {}))
    w["fluid"]["u_center_range"] = WIDE_U
    w["theta_box"] = {k: v for k, v in WIDE_BOX.items() if k in theta_columns(cfg.get("model", "noslip"))}
    return w


def where_label(c, cfg):
    """Where a profile lies relative to the original (narrow) training distribution, in the coordinates that set the
    measured profile: shape (beta, n[, phi]) and scale (kappa, centreline velocity). The narrow prior's support in
    kappa = ln(K beta / tau_y) is [ln(K_lo beta / ty_hi), ln(K_hi beta / ty_lo)]."""
    pr = cfg["prior"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    shape_in = np.array((c.n >= pr["n"]["low"]) & (c.n <= pr["n"]["high"]) & (c.beta >= pr["beta"]["low"])
                        & (c.beta <= pr["beta"]["high"]))
    if "phi" in pr:
        shape_in &= np.array((c.phi >= pr["phi"]["low"]) & (c.phi <= pr["phi"]["high"]))
    k_lo = np.log(pr["K"]["low"] * c.beta / pr["tau_y"]["high"])
    k_hi = np.log(pr["K"]["high"] * c.beta / pr["tau_y"]["low"])
    scale_in = np.array((c.kappa >= k_lo) & (c.kappa <= k_hi) & (c.u_center >= lo_u) & (c.u_center <= hi_u))
    lab = np.where(shape_in & scale_in, "inside", np.where(shape_in, "scale outside", "shape outside"))
    return lab.astype(object)


def fit_all(obs, cfg, model, lo, hi, prior, tag):
    th = []
    for i, row in obs.conds.iterrows():
        rng = derive_rng(cfg["seed"], tag, row.condition_id)
        th.append(fit_profile(obs.x, obs.u_noisy[i], row.R, lo, hi, 3, cfg["nls"]["max_nfev"], rng, model,
                              prior=prior)["theta"])
    return np.array(th)


def wide():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, metas = [], []
    for name in ("conf_noslip", "conf_slip"):
        cfg = load_config(f"configs/{name}.yaml")
        model = cfg.get("model", "noslip")
        wcfg = wide_cfg(cfg)
        kw = dict(prior=wcfg["prior"], u_range=WIDE_U, phi=wcfg["prior"].get("phi"))
        pool = make_obs(cfg, draw_conditions(wcfg, max(N_WIDE), derive_rng(cfg["seed"], "wide_train"), f"wtr{name}", **kw),
                        "wide_obs")
        va = make_obs(cfg, draw_conditions(wcfg, 1000, derive_rng(cfg["seed"], "wide_val"), f"wva{name}", **kw), "wide_obs")
        tests = {"original test set": load_observations(cfg, "test", 8, NOISE),
                 "wide test set": make_obs(cfg, draw_conditions(wcfg, N_WIDE_TEST, derive_rng(cfg["seed"], "wide_test"),
                                                                f"wte{name}", **kw), "wide_obs")}
        nets = {}
        lam = json.loads((ROOT / "results" / name / "compute_cost.json").read_text())["lambda_star"]
        nets["Network, original prior"] = [load_checkpoint(ROOT / "checkpoints" / name / f"mlp_lam{lam:g}_seed{s}.npz")[:2]
                                             for s in SEEDS]
        for N in N_WIDE:
            ck = ROOT / "checkpoints" / f"{wcfg['name']}_N{N}"
            ck.mkdir(parents=True, exist_ok=True)
            nn = []
            for seed in SEEDS:
                net, std, th_sd, meta, _ = train_one(wcfg, 1.0, seed, tr=subset(pool, N), va=va)
                save_checkpoint(ck / f"mlp_seed{seed}.npz", net, std, th_sd, dict(meta, N=N, prior="wide"))
                nn.append((net, std))
                metas.append(dict(generator=name, N=N, **meta))
            nets[f"Network, wide prior, N = {N}"] = nn
            print(f"{name}: wide network N={N} trained", flush=True)
        lo, hi = box_arrays(wcfg["theta_box"], model)
        wtr = pool.conds
        priors = {"LS, 3 starts": None, "MAP, original prior": prior_from_config(cfg),
                  "MAP, wide prior": dict(mu=wtr[theta_columns(model)].mean().values,
                                          sd=wtr[theta_columns(model)].std().values, noise_rel=NOISE)}
        for tname, te in tests.items():
            c = te.conds
            where = where_label(c, cfg)
            preds = {k: predict_theta(v, te) for k, v in nets.items()}
            for meth, prior in priors.items():
                t0 = time.perf_counter()
                preds[meth] = fit_all(te, cfg, model, lo, hi, prior, "wide_nls")
                print(f"{name} / {tname}: {meth} ({time.perf_counter() - t0:.0f} s)", flush=True)
            for meth, th in preds.items():
                rows.append(pd.DataFrame(dict(generator=name, test_set=tname, method=meth, condition_id=c.condition_id,
                                              where=where, beta=c.beta.values, n=c.n.values, err=flow_err(th, c))))
        per = pd.concat(rows, ignore_index=True)
        per.to_csv(OUT / "wide_per_case.csv", index=False)
    pd.DataFrame(metas).to_csv(OUT / "wide_meta.csv", index=False)
    summ = []
    for keys, q in per.groupby(["generator", "test_set", "method", "where"]):
        summ.append(dict(zip(["generator", "test_set", "method", "where"], keys), **summarize(q.err)))
    for keys, q in per.groupby(["generator", "test_set", "method"]):
        summ.append(dict(zip(["generator", "test_set", "method"], keys), where="all", **summarize(q.err)))
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "wide_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(summ.round(4).to_string())


def budget_ci():
    """Paired bootstrap (5000 resamples) of network minus exact posterior mean, per simulation budget."""
    b = pd.read_csv(OUT / "budget_per_case.csv")
    pm = pd.read_csv(ROOT / "results" / "bayes_reference" / "per_case.csv")
    pm = pm[pm.method == "posterior mean, exact prior"].set_index(["generator", "condition_id"]).err_flowcurve_logrms

    def stats(e):
        return np.array([np.median(e), np.sqrt(np.mean(e ** 2)), np.mean(e > 0.1)])
    rows = []
    for (gen, N), q in b.groupby(["generator", "N"]):
        q = q.set_index("condition_id")
        e, p = q.err.values, pm.loc[gen].loc[q.index].values
        idx = derive_rng(20261028, "budget_ci", gen, int(N)).integers(0, len(e), (5000, len(e)))
        boot = np.array([stats(e[i]) - stats(p[i]) for i in idx])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        d = stats(e) - stats(p)
        for k, name in enumerate(("median", "rms", "share_gt_10pct")):
            rows.append(dict(generator=gen, N=int(N), statistic=name, network_minus_postmean=d[k], ci_lo=lo[k], ci_hi=hi[k]))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "budget_vs_postmean_ci.csv", index=False)
    print((out.set_index(["generator", "N", "statistic"]) * 100).round(2).to_string())


def physics_ci():
    """Paired bootstrap (5000 resamples) of the physics-loss network (lambda = 1) minus the data-only network
    (lambda = 0) trained on the same simulations with the same seeds, per budget and generator."""
    a = pd.read_csv(OUT / "budget_per_case.csv").set_index(["generator", "N", "condition_id"]).err
    b = pd.read_csv(OUT / "budget_lam0_per_case.csv").set_index(["generator", "N", "condition_id"]).err

    def stats(e):
        return np.array([np.median(e), np.sqrt(np.mean(e ** 2)), np.mean(e > 0.1)])
    rows = []
    for (gen, N), q in b.groupby(level=["generator", "N"]):
        e0 = q.values
        e1 = a.loc[q.index].values
        idx = derive_rng(20261029, "physics_ci", gen, int(N)).integers(0, len(e0), (5000, len(e0)))
        boot = np.array([stats(e1[i]) - stats(e0[i]) for i in idx])
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        d = stats(e1) - stats(e0)
        for k, name in enumerate(("median", "rms", "share_gt_10pct")):
            rows.append(dict(generator=gen, N=int(N), statistic=name, physics=stats(e1)[k], data_only=stats(e0)[k],
                             physics_minus_data_only=d[k], ci_lo=lo[k], ci_hi=hi[k],
                             share_cases_physics_better=float(np.mean(e1 < e0))))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "physics_vs_data_only_ci.csv", index=False)
    pd.set_option("display.width", 220)
    print(out.round(4).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["budget", "budget_lam0", "budget_ci", "physics_ci", "wide", "budget_merge",
                                     "budget_lam0_merge", "budget_agreement", "budget_lam0_agreement"])
    ap.add_argument("--generator", choices=["conf_noslip", "conf_slip"], default=None,
                    help="budget / budget_lam0 for one generator only (run both, then budget_merge)")
    a = ap.parse_args(argv)
    names = (a.generator,) if a.generator else ("conf_noslip", "conf_slip")
    {"budget": lambda: budget(1.0, names), "budget_lam0": lambda: budget(0.0, names), "budget_ci": budget_ci,
     "physics_ci": physics_ci, "wide": wide, "budget_merge": budget_merge, "budget_lam0_merge": lambda: budget_merge(0.0),
     "budget_agreement": budget_agreement, "budget_lam0_agreement": lambda: budget_agreement(0.0)}[a.part]()


if __name__ == "__main__":
    main()
