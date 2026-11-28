"""Checks a fluid-mechanics reader asks for (post hoc).

python -m src.expert_checks gradient   # model-free gradient method, synthetic test sets (m = 8, 20) and measured profiles
python -m src.expert_checks dense      # LS and MAP on 20 points, and on 8 points without the wall, per measured profile
python -m src.expert_checks blind      # no reading at the wall: 8 points from the axis to 0.9 R (train, fit, detect, measured)
python -m src.expert_checks wallstress # every method under a +-5 % error in the wall shear stress (measured profiles)
python -m src.expert_checks slip       # measured wall velocity against wall shear stress, data set A
python -m src.expert_checks design     # bound on the yield stress from two profiles at different plug radii
python -m src.expert_checks reference  # original authors' own fits against their rheometers; shear-rate windows; Hedstrom
python -m src.expert_checks all

Gradient method (the local shear-rate / stress method of in-line rheometry): between neighbouring points the shear rate is
the finite difference -du/dr and the shear stress is tau_w r/R at the midpoint. Intervals whose shear rate is not above
twice its noise level (velocity noise assumed 1 % of the maximum velocity, as for the MAP fit) are treated as plug and left
out, and a Herschel-Bulkley law is fitted to the remaining points by least squares in log stress (n in the box of the other
methods). A uniform slip velocity cancels in the differences, so the method is unaffected by it. With fewer than three
usable points no law is returned and the profile counts as a failure (error = inf).
Outputs: results/expert/*.csv
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import load_nets, predict_and_residual, relative_misfit
from src.data import ObsSet, load_observations
from src.eval_map import prior_from_config
from src.eval_peixinho import BOX
from src.experimental_ingest import sample_at
from src.fit_nls import box_arrays, fit_profile
from src.generalization import fit_all, flow_err, predict_theta, summarize
from src.ingest_garciablanco import sample_sym
from src.ingest_peixinho import sample_with_wall
from src.metrics import flow_curve_log_rms, wall_shear_rate
from src.mlp import features
from src.multi_profile import fisher_physical
from src.sensor_sampling import observe
from src.train_synthetic import train_one

OUT = ROOT / "results" / "expert"
EXP = ROOT / "data" / "experimental"
NOISE = 0.01
X8 = np.arange(8) / 7
X20 = np.arange(20) / 19
XBLIND = 0.9 * np.arange(8) / 7
GENS = {"conf_noslip": "noslip", "conf_slip": "slip"}
SETS = (("A", "hadjarab2024", lambda d, x: sample_at(d, x)[0]),
        ("B", "peixinho2004", lambda d, x: sample_with_wall(d, x)[0]),
        ("C", "garciablanco2023", lambda d, x: sample_sym(d, x)[0]))
CONSISTENT = ["F1", "F2", "F3", "P1", "P2", "GB_C1"]  # references that describe their own pipe flow (Methods)


def measured():
    """All 35 measured profiles: set, ids, R, tau_w, rheometer reference and a sampler u(x) [m/s]."""
    out = []
    for s, stem, smp in SETS:
        prof, idx = pd.read_csv(EXP / f"{stem}_profiles.csv"), pd.read_csv(EXP / f"{stem}_profile_index.csv")
        for _, p in idx.iterrows():
            d = prof[prof.profile_id == p.profile_id]
            out.append(dict(set=s, material_id=p.material_id, profile_id=p.profile_id, R=float(p.R_m),
                            tau_w=float(p.tau_w), ty=float(p.tau_y_ref), K=float(p.K_ref), n=float(p.n_ref),
                            u=(lambda x, d=d, smp=smp: smp(d, np.asarray(x, float)))))
    return out


# --------------------------------------------------------------------------------------------------- gradient method
def gradient_points(x, u, R, tau_w):
    """Shear rate (finite differences) and shear stress at the midpoints between neighbouring points."""
    x, u = np.asarray(x, float), np.asarray(u, float)
    xm = 0.5 * (x[1:] + x[:-1])
    gd = -(u[1:] - u[:-1]) / ((x[1:] - x[:-1]) * R)
    return gd, tau_w * xm, xm


def gradient_method(x, u, R, tau_w, noise_rel=NOISE, n_box=(0.2, 1.2), seed=0):
    """Herschel-Bulkley law (tau_y, K, n) from the gradient method, plus the points used. NaNs if < 3 usable points."""
    gd, tau, xm = gradient_points(x, u, R, tau_w)
    sig_gd = np.sqrt(2.0) * noise_rel * np.max(np.abs(u)) / (np.diff(np.asarray(x, float)) * R)
    keep = gd > 2.0 * sig_gd
    pts = dict(gd=gd, tau=tau, keep=keep)
    if keep.sum() < 3:
        return (np.nan, np.nan, np.nan), pts
    g, t = gd[keep], tau[keep]

    def res(p):
        return np.log(p[0] + np.exp(p[1]) * g ** p[2]) - np.log(t)

    rng = np.random.default_rng(seed)
    lo, hi = np.array([0.0, -12.0, n_box[0]]), np.array([t.max(), 12.0, n_box[1]])
    starts = [np.array([0.5 * t.min(), np.log(np.median(t / np.sqrt(g))), 0.5])]
    starts += [lo + rng.uniform(0.05, 0.95, 3) * (hi - lo) for _ in range(2)]
    best = None
    for s0 in starts:
        r = least_squares(res, np.clip(s0, lo + 1e-9, hi - 1e-9), bounds=(lo, hi))
        if best is None or r.cost < best.cost:
            best = r
    ty, lk, n = best.x
    return (ty, np.exp(lk), n), pts


def _err(est, ty, K, n, tw):
    if not np.all(np.isfinite(est)):
        return np.inf
    return float(flow_curve_log_rms(*est, ty, K, n, tw)[0])


def gradient():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, model in GENS.items():
        cfg = load_config(f"configs/{name}.yaml")
        te = load_observations(cfg, "test", 8, NOISE)
        c = te.conds
        _, u20 = observe(c, X20, NOISE, cfg["seed"], tag="expert_m20", model=model)
        for m, x, U in ((8, X8, te.u_noisy), (20, X20, u20)):
            t0 = time.perf_counter()
            errs = [_err(gradient_method(x, U[i], r.R, r.tau_w)[0], r.tau_y, r.K, r.n, r.tau_w)
                    for i, r in c.reset_index(drop=True).iterrows()]
            ms = 1e3 * (time.perf_counter() - t0) / len(c)
            rows.append(dict(generator=name, m=m, method="Gradient method", ms_per_profile=ms,
                             failed=int(np.sum(~np.isfinite(errs))), **summarize(errs)))
            if m == 20:  # LS and MAP at m = 20 for comparison (m = 8 values are in Table 2 of the paper)
                obs = ObsSet(conds=c, x=x, u_noisy=U, u_clean=None, m=20, noise=NOISE)
                lo, hi = box_arrays(cfg["theta_box"], model)
                for meth, prior in (("LS, 3 starts", None), ("MAP, Gaussian prior", prior_from_config(cfg))):
                    th = fit_all(obs, cfg, model, lo, hi, prior, f"expert_m20_{meth[:3]}")
                    rows.append(dict(generator=name, m=20, method=meth, failed=0, **summarize(flow_err(th, c))))
        print(name, "done", flush=True)
    syn = pd.DataFrame(rows)
    syn.to_csv(OUT / "gradient_synthetic.csv", index=False)
    meas = []
    for p in measured():
        for m, x in ((8, X8), (20, X20)):
            est, pts = gradient_method(x, p["u"](x), p["R"], p["tau_w"])
            meas.append(dict(set=p["set"], material_id=p["material_id"], profile_id=p["profile_id"], m=m,
                             method="Gradient method", tau_y_hat=est[0], K_hat=est[1], n_hat=est[2],
                             n_used=int(pts["keep"].sum()), err=_err(est, p["ty"], p["K"], p["n"], p["tau_w"])))
    meas = pd.DataFrame(meas)
    meas.to_csv(OUT / "gradient_measured.csv", index=False)
    pd.set_option("display.width", 220)
    print(syn.round(4).to_string(index=False))
    print(meas.groupby(["m", "material_id"]).err.median().unstack(0).round(3).to_string())


# --------------------------------------------------------------------------------------------------- 20 points
def dense():
    OUT.mkdir(parents=True, exist_ok=True)
    cfgs = {m: load_config(f"configs/conf_{m}.yaml") for m in ("noslip", "slip")}
    rows = []
    for p in measured():
        for mm, x in ((8, X8), (20, X20), ("8, no wall", XBLIND)):
            u = p["u"](x)
            for model, cfg in cfgs.items():
                lo, hi = box_arrays(BOX, model)
                for meth, prior in (("LS", None), ("MAP", prior_from_config(cfg))):
                    r = fit_profile(x, u, p["R"], lo, hi, 3, 2000,
                                    derive_rng(20261110, "expert_dense", p["profile_id"], model, meth, mm), model,
                                    prior=prior)
                    ty, K, n = ph.physical_from_theta(*r["theta"][:3], p["tau_w"])
                    rows.append(dict(set=p["set"], material_id=p["material_id"], profile_id=p["profile_id"], m=mm,
                                     method=f"{meth} ({model})", tau_y_hat=ty, K_hat=K, n_hat=n,
                                     err=_err((ty, K, n), p["ty"], p["K"], p["n"], p["tau_w"]),
                                     misfit=float(relative_misfit(x, u / p["R"], r["theta"], model)[0])))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "dense_measured.csv", index=False)
    pd.set_option("display.width", 220)
    print(d.groupby(["method", "m", "material_id"]).err.median().unstack("material_id").round(3).to_string())


# --------------------------------------------------------------------------------------------------- no wall reading
def _reobserve(cfg, obs, x, tag):
    clean, noisy = observe(obs.conds, x, NOISE, cfg["seed"], tag=tag, model=cfg.get("model", "noslip"))
    return ObsSet(conds=obs.conds, x=x, u_noisy=noisy, u_clean=clean, m=len(x), noise=NOISE)


def blind():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, nets, obs_all = [], {}, {}
    for name, model in GENS.items():
        cfg = load_config(f"configs/{name}.yaml")
        lo, hi = box_arrays(cfg["theta_box"], model)
        base = {s: load_observations(cfg, s, 8, NOISE) for s in ("train", "val", "test")}
        obs = {s: _reobserve(cfg, o, XBLIND, f"blind_{s}") for s, o in base.items()}
        obs_all[name] = obs
        nets[name] = []
        for seed in (0, 1, 2):
            net, std, _, _, _ = train_one(cfg, 1.0, seed, tr=obs["train"], va=obs["val"])
            nets[name].append((net, std))
        te = obs["test"]
        for meth, th in (("Network", predict_theta(nets[name], te)),
                         ("LS, 3 starts", fit_all(te, cfg, model, lo, hi, None, "blind_ls")),
                         ("MAP, Gaussian prior", fit_all(te, cfg, model, lo, hi, prior_from_config(cfg), "blind_map"))):
            e = flow_err(th, te.conds)
            rows.append(dict(generator=name, method=meth, **summarize(e),
                             median_small_plug=float(np.median(e[te.conds.beta.values < 0.15]))))
        print(name, "done", flush=True)
    syn = pd.DataFrame(rows)
    syn.to_csv(OUT / "blind_synthetic.csv", index=False)
    # slip detection with the no-slip network, without a wall reading
    ns = nets["conf_noslip"]
    _, r_val = predict_and_residual(ns, "noslip", XBLIND, obs_all["conf_noslip"]["val"].u_noisy,
                                    obs_all["conf_noslip"]["val"].conds.R.values)
    thr = float(np.quantile(r_val, 0.99))
    det = []
    for gen in GENS:
        te = obs_all[gen]["test"]
        th, r = predict_and_residual(ns, "noslip", XBLIND, te.u_noisy, te.conds.R.values)
        e = flow_err(th, te.conds)
        big = e > 0.1
        det.append(dict(test_set=gen, flag_rate=float(np.mean(r > thr)), n_err_gt_10pct=int(big.sum()),
                        share_large_flagged=float(np.mean(r[big] > thr)) if big.any() else np.nan,
                        median_err=float(np.median(e)), threshold=thr))
    det = pd.DataFrame(det)
    det.to_csv(OUT / "blind_detection.csv", index=False)
    # measured profiles at the blind layout
    meas = []
    for p in measured():
        u = p["u"](XBLIND)[None, :]
        for name, model in GENS.items():
            X, v_obs, _ = features(XBLIND, u, np.array([p["R"]]))
            ths = np.array([net.forward(std(X))[0][0] for net, std in nets[name]])
            errs = [_err(ph.physical_from_theta(t[0], t[1], t[2], p["tau_w"]), p["ty"], p["K"], p["n"], p["tau_w"])
                    for t in ths]
            r = float(relative_misfit(XBLIND, v_obs, ths.mean(0)[None, :], model)[0])
            tm = ths.mean(0)
            meas.append(dict(set=p["set"], material_id=p["material_id"], profile_id=p["profile_id"], network=name,
                             err=_err(ph.physical_from_theta(tm[0], tm[1], tm[2], p["tau_w"]), p["ty"], p["K"], p["n"],
                                      p["tau_w"]),
                             err_mean_of_copies=float(np.mean(errs)), misfit=r,
                             flagged=bool(r > thr) if name == "conf_noslip" else np.nan))
    meas = pd.DataFrame(meas)
    meas.to_csv(OUT / "blind_measured.csv", index=False)
    pd.set_option("display.width", 220)
    print(syn.round(4).to_string(index=False))
    print(det.round(4).to_string(index=False))
    print(meas.groupby(["network", "material_id"]).agg(err=("err", "median"), err_copies=("err_mean_of_copies", "median"),
                                                      flagged=("flagged", "sum")).round(3).to_string())


# --------------------------------------------------------------------------------------------------- wall stress error
def _log_err(est, ty, K, n, tw, npts=50):
    gw = wall_shear_rate(ty, K, n, tw)
    gd = gw * 10.0 ** np.linspace(-2, 0, npts)
    return np.log((est[0] + est[1] * gd ** est[2]) / (ty + K * gd ** n))


def wallstress():
    """Every estimator infers theta from the velocities alone, so an error delta in tau_w multiplies every estimated
    stress by (1 + delta) and adds ln(1 + delta) to the log flow-curve error, for all methods alike."""
    OUT.mkdir(parents=True, exist_ok=True)
    preds = _paper_estimates()
    ref = {p["profile_id"]: p for p in measured()}
    rows = []
    for _, q in preds.iterrows():
        p = ref[q.profile_id]
        e = _log_err((q.tau_y_hat, q.K_hat, q.n_hat), p["ty"], p["K"], p["n"], p["tau_w"])
        for delta in (-0.05, 0.0, 0.05):
            rows.append(dict(material_id=q.material_id, profile_id=q.profile_id, method=q.method, delta=delta,
                             err=float(np.sqrt(np.mean((e + np.log1p(delta)) ** 2)))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "wallstress.csv", index=False)
    med = d.groupby(["method", "material_id", "delta"]).err.median().unstack("delta")
    med["max_change"] = np.maximum(np.abs(med[-0.05] - med[0.0]), np.abs(med[0.05] - med[0.0]))
    med.to_csv(OUT / "wallstress_summary.csv")
    pd.set_option("display.width", 220)
    print(med.round(3).to_string())
    print("largest change of a per-fluid median:", round(float(med.max_change.max()), 4))


def _paper_estimates():
    """Per-profile estimates of the slip network (its three copies averaged), the MAP and LS fits with the slip model,
    all at m = 8 without the wall correction."""
    a = pd.read_csv(ROOT / "results" / "real" / "experimental_predictions.csv")
    b = pd.read_csv(ROOT / "results" / "real_lab2" / "peixinho_predictions.csv")
    c = pd.read_csv(ROOT / "results" / "real_lab3" / "predictions.csv")
    d = pd.concat([a, b, c], ignore_index=True)
    keep = {"MLP slip-trained (L_param + λ L_phys)": "Slip network", "MAP-NLS (slip prior)": "MAP (slip)",
            "NLS per-profile (slip)": "LS (slip)"}
    d = d[d.method.isin(keep) & (d.inputs == "m8")].copy()
    d["method"] = d.method.map(keep)
    # the three copies of the network are averaged in (tau_y, ln K, n), i.e. in theta at the profile's wall stress
    d["lnK"] = np.log(d.K_hat)
    d = d.groupby(["material_id", "profile_id", "method"], as_index=False, sort=False)[["tau_y_hat", "lnK", "n_hat"]].mean()
    d["K_hat"] = np.exp(d.lnK)
    return d[["material_id", "profile_id", "method", "tau_y_hat", "K_hat", "n_hat"]]


# --------------------------------------------------------------------------------------------------- slip law
def slip():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in measured():
        if p["set"] != "A":
            continue
        rows.append(dict(material_id=p["material_id"], profile_id=p["profile_id"], tau_w=p["tau_w"], tau_y=p["ty"],
                         u_wall=float(p["u"](np.array([1.0]))[0]), u_center=float(p["u"](np.array([0.0]))[0])))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "slip_points.csv", index=False)
    fits = []
    for mat, q in list(d.groupby("material_id")) + [("all, tau_w / tau_y", d)]:
        xv = np.log(q.tau_w / q.tau_y) if mat.startswith("all") else np.log(q.tau_w)
        yv = np.log(q.u_wall)
        A = np.c_[np.ones(len(q)), xv]
        coef, res, *_ = np.linalg.lstsq(A, yv, rcond=None)
        dof = len(q) - 2
        s2 = float(np.sum((yv - A @ coef) ** 2) / dof)
        se = np.sqrt(np.diag(s2 * np.linalg.inv(A.T @ A)))
        from scipy.stats import t as tdist
        h = tdist.ppf(0.975, dof) * se[1]
        fits.append(dict(material_id=mat, n_profiles=len(q), exponent=coef[1], ci_lo=coef[1] - h, ci_hi=coef[1] + h,
                         prefactor=float(np.exp(coef[0])), wall_over_center_min=float((q.u_wall / q.u_center).min()),
                         wall_over_center_max=float((q.u_wall / q.u_center).max()),
                         tau_w_over_tau_y_min=float((q.tau_w / q.tau_y).min()),
                         tau_w_over_tau_y_max=float((q.tau_w / q.tau_y).max())))
    f = pd.DataFrame(fits)
    f.to_csv(OUT / "slip_law.csv", index=False)
    pd.set_option("display.width", 220)
    print(d.round(5).to_string(index=False))
    print(f.round(3).to_string(index=False))


# --------------------------------------------------------------------------------------------------- design
def design():
    """Cramer-Rao bound on tau_y (relative) for one profile at plug radius b and for two profiles at plug radii (b1, b2),
    m = 8 points from the axis to the wall, 1 % noise, tau_y = 1 Pa, K = 1 Pa s^n, n = 0.3, 0.5, 0.7."""
    OUT.mkdir(parents=True, exist_ok=True)
    betas = np.round(np.arange(0.05, 0.71, 0.05), 2)
    rows = []
    for n in (0.3, 0.5, 0.7):
        for i, b1 in enumerate(betas):
            for b2 in betas[i:]:
                tws = [1.0 / b1] if b1 == b2 else [1.0 / b1, 1.0 / b2]
                C = np.linalg.pinv(fisher_physical(1.0, 1.0, n, tws))
                rows.append(dict(n=n, beta1=b1, beta2=b2, profiles=len(tws), rel_sd_tau_y=float(np.sqrt(C[0, 0])),
                                 sd_n=float(np.sqrt(C[2, 2]))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "design_bound.csv", index=False)
    pd.set_option("display.width", 220)
    for n, q in d.groupby("n"):
        one = q[q.profiles == 1].set_index("beta1").rel_sd_tau_y
        two = q[q.profiles == 2]
        best = two.loc[two.rel_sd_tau_y.idxmin()]
        print(f"n={n}: single profile best {one.min():.4f} at beta={one.idxmin()}, small plug 0.1: {one[0.1]:.3f};"
              f" best pair ({best.beta1}, {best.beta2}) {best.rel_sd_tau_y:.4f}")
        for b2 in (0.3, 0.4, 0.5, 0.6, 0.7):
            r = two[(two.beta1 == 0.1) & (two.beta2 == b2)]
            if len(r):
                print(f"   pair (0.1, {b2}): {r.rel_sd_tau_y.iloc[0]:.4f}")


# --------------------------------------------------------------------------------------------------- reference
def reference():
    OUT.mkdir(parents=True, exist_ok=True)
    rho = load_config("configs/conf_noslip.yaml")["fluid"]["rho"]
    ms = measured()
    win = []
    for p in ms:
        gw = float(wall_shear_rate(p["ty"], p["K"], p["n"], p["tau_w"]))
        win.append(dict(set=p["set"], material_id=p["material_id"], profile_id=p["profile_id"], gd_wall=gw,
                        gd_low=gw / 100))
    win = pd.DataFrame(win)
    win.to_csv(OUT / "shear_rate_windows.csv", index=False)
    fl = {}
    for p in ms:
        fl.setdefault(p["material_id"], p)
    he = pd.DataFrame([dict(material_id=k, D=2 * p["R"], hedstrom=rho * (2 * p["R"]) ** 2
                            * p["ty"] ** ((2 - p["n"]) / p["n"]) / p["K"] ** (2 / p["n"])) for k, p in fl.items()])
    he.to_csv(OUT / "hedstrom.csv", index=False)
    a = pd.read_csv(ROOT / "results" / "real" / "experimental_predictions.csv")
    a = a[a.method.str.startswith("Authors")][["material_id", "profile_id", "err_flowcurve_logrms"]]
    c = pd.read_csv(EXP / "garciablanco2023_profile_index.csv")
    c["err_flowcurve_logrms"] = flow_curve_log_rms(c.tau_y_pivfit, c.K_pivfit, c.n_pivfit, c.tau_y_ref, c.K_ref,
                                                   c.n_ref, c.tau_w)
    auth = pd.concat([a, c[["material_id", "profile_id", "err_flowcurve_logrms"]]], ignore_index=True)
    auth.to_csv(OUT / "authors_fits_vs_rheometer.csv", index=False)
    pd.set_option("display.width", 220)
    print(win.groupby("material_id")[["gd_low", "gd_wall"]].agg(["min", "max"]).round(3).to_string())
    print(he.round(1).to_string(index=False))
    print(auth.groupby("material_id").err_flowcurve_logrms.agg(["median", "min", "max", "count"]).round(3).to_string())


def main(argv=None):
    parts = {"gradient": gradient, "dense": dense, "blind": blind, "wallstress": wallstress, "slip": slip,
             "design": design, "reference": reference}
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=list(parts) + ["all"])
    a = ap.parse_args(argv)
    for name, f in parts.items():
        if a.part in (name, "all"):
            f()


if __name__ == "__main__":
    main()
