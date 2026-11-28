"""One rheology per fluid from all its profiles (post hoc; analysis plan fixed before it was run).

python -m src.multi_profile bound        # Cramer-Rao bound for J profiles of one fluid at different pressure gradients
python -m src.multi_profile synthetic    # synthetic fluids with J = 5 profiles: single-profile vs pooled vs joint fits
python -m src.multi_profile experimental # every measured fluid with more than one profile

A rheometer measures one fluid at several shear rates; in a pipe, several pressure gradients play that role. Profiles
of one fluid share (tau_y, K, n) but have different plug radii beta_j = tau_y / tau_w,j, so together they constrain the
parameters that a single profile leaves undetermined. Estimators of the fluid's law:
  single profile   the network estimate from each profile alone (the paper's per-profile result)
  pooled mean      mean over profiles of (tau_y, ln K, n) from the network
  pooled, Gaussian product of the per-profile Gaussian posteriors (full predicted covariance, src/uq.py)
  joint LS         one least-squares fit to all profiles (src/fit_joint.py), with one slip velocity per profile for
                   the slip model
  joint MAP        the same fit with the Gaussian approximation of the training prior, counted once per fluid
  tube viscometry  (python -m src.multi_profile tube) the classical route without velocimetry: the Herschel-Bulkley
                   flow-rate relation fitted to the (flow rate, pressure gradient) pairs of a fluid, no slip
Each fluid-level estimate is scored on every profile's own shear-rate range and the median is taken over profiles, so
the numbers compare directly with the per-profile errors.
"""
import argparse

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import X8, load_nets, real_inputs
from src.eval_map import prior_from_config
from src.fit_joint import fit_material
from src.metrics import flow_curve_log_rms, wall_shear_rate
from src.models import get_spec
from src.sample_synthetic import _draw
from src.uq import load_var, predict

OUT = ROOT / "results" / "multi_profile"
NOISE = 0.01
J = 5
N_FLUIDS = 300


# ---------------------------------------------------------------------------------------------------------------
def fisher_physical(ty, K, n, tws, noise=NOISE):
    """Fisher information of phi = (tau_y, ln K, n) from no-slip profiles at wall stresses tws (m = 8 points)."""
    F = np.zeros((3, 3))
    for tw in np.atleast_1d(tws):
        th = np.array([[ty / tw, n, np.log(K / tw)]])
        v, Jt = get_spec("noslip")["fn"](X8, th)
        sig = noise * v[0, 0]
        M = np.array([[1.0 / tw, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])  # d(beta, n, kappa) / d(tau_y, lnK, n)
        Jp = Jt[0] @ M
        F += Jp.T @ Jp / sig ** 2
    return F


def flow_curve_sd(C, ty, K, n, gd):
    t = ty + K * gd ** n
    g = np.stack([1 / t, K * gd ** n / t, K * gd ** n * np.log(gd) / t], axis=1)
    return np.sqrt(np.einsum("ij,jk,ik->i", g, C, g))


def bound():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    ty, K, n = 1.0, 1.0, 0.5
    betas = np.array([0.6, 0.45, 0.3, 0.2, 0.12, 0.06])  # from the largest plug to the smallest
    tws = ty / betas
    gw = wall_shear_rate(ty, K, n, tws)
    gd = np.geomspace(gw.min() / 100, gw.max(), 80)
    for Jn in range(1, len(betas) + 1):
        for subset, name in ((tws[:Jn], "largest plugs first"), (tws[::-1][:Jn], "smallest plugs first")):
            F = fisher_physical(ty, K, n, subset)
            C = np.linalg.pinv(F)
            rows.append(dict(order=name, J=Jn, rel_sd_tau_y=np.sqrt(C[0, 0]) / ty, sd_n=np.sqrt(C[2, 2]),
                             sd_lnK=np.sqrt(C[1, 1]), flowcurve_sd_rms=float(np.sqrt(np.mean(flow_curve_sd(C, ty, K, n,
                                                                                                           gd) ** 2))),
                             cond=np.linalg.cond(F)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "bound.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.round(4).to_string())


# ---------------------------------------------------------------------------------------------------------------
def _fluids(cfg, rng, slip):
    """N_FLUIDS fluids from the training prior, each with J pressure gradients whose beta ~ U(0.05, 0.85) pass the
    laminar and measurability filters."""
    R, rho = cfg["geometry"]["R"], cfg["fluid"]["rho"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    out = []
    while len(out) < N_FLUIDS:
        ty, K, n = _draw(cfg["prior"]["tau_y"], rng, 1)[0], _draw(cfg["prior"]["K"], rng, 1)[0], \
            _draw(cfg["prior"]["n"], rng, 1)[0]
        prof = []
        for _ in range(200):
            beta = rng.uniform(0.05, 0.85)
            phi = rng.uniform(0, 2) if slip else 0.0
            tw = ty / beta
            G = ph.pressure_gradient_from_wall_stress(tw, R)
            uc0 = ph.hb_velocity(0.0, ty, K, n, R, G)
            U = ph.hb_bulk_velocity(ty, K, n, R, G) + phi * uc0
            uc = uc0 * (1 + phi)
            if ph.reynolds_metzner_reed(U, tw, rho) <= cfg["fluid"]["Re_MR_max"] and lo_u <= uc <= hi_u:
                prof.append((tw, phi, uc))
            if len(prof) == J:
                break
        if len(prof) == J:
            out.append(dict(tau_y=ty, K=K, n=n, profiles=prof))
    return out


def _score(est, true, tws):
    """Median over profiles of the flow-curve error of one fluid-level estimate on each profile's range."""
    ty, K, n = est
    return float(np.median([flow_curve_log_rms(ty, K, n, true[0], true[1], true[2], tw)[0] for tw in tws]))


def pool(th, C, tws, prior=None):
    """Physical parameters per profile and pooled estimates of phi = (tau_y, ln K, n).

    mean      the mean over profiles.
    weighted  the product of the per-profile Gaussian posteriors with their full predicted covariance (src/uq.py),
              mapped linearly to phi. Every factor contains the training prior, so the prior is counted J times.
    once      the same product divided by the prior raised to the power (J - 1), so that it is counted once:
              p(phi | all profiles) ~ prod_j p(phi | profile j) / prior^(J-1). The prior of a fluid is taken as the
              geometric mean of the J per-profile Gaussian priors (prior = dict(mu, sd) in theta), each mapped to phi.
    Returns the per-profile parameters, the three estimates and the covariances of the last two."""
    tws = np.asarray(tws)
    J = len(tws)
    ty, lnK, n = th[:, 0] * tws, th[:, 2] + np.log(tws), th[:, 1]
    mean = (np.mean(ty), np.exp(np.mean(lnK)), np.mean(n))
    Pm, b = np.zeros((3, 3)), np.zeros(3)
    Qm, q = np.zeros((3, 3)), np.zeros(3)
    for j, tw in enumerate(tws):
        A = np.array([[tw, 0, 0], [0, 0, 1.0], [0, 1.0, 0]])  # phi = A theta + (0, ln tw, 0)
        Cp = A @ C[j][:3, :3] @ A.T
        Pj = np.linalg.inv(Cp)
        Pm += Pj
        b += Pj @ np.array([ty[j], lnK[j], n[j]])
        if prior is not None:
            Qj = np.linalg.inv(A @ np.diag(np.asarray(prior["sd"])[:3] ** 2) @ A.T)
            Qm += Qj
            q += Qj @ (A @ np.asarray(prior["mu"])[:3] + np.array([0.0, np.log(tw), 0.0]))
    phi = np.linalg.solve(Pm, b)
    weighted = (max(phi[0], 0.0), np.exp(phi[1]), phi[2])
    out = dict(per=np.c_[ty, np.exp(lnK), n], mean=mean, weighted=weighted, cov_weighted=np.linalg.inv(Pm),
               phi_weighted=phi)
    if prior is not None:
        P1, b1 = Pm - (J - 1) / J * Qm, b - (J - 1) / J * q
        if np.all(np.linalg.eigvalsh(P1) > 0):
            phi1 = np.linalg.solve(P1, b1)
            out.update(once=(max(phi1[0], 0.0), np.exp(phi1[1]), phi1[2]), cov_once=np.linalg.inv(P1), phi_once=phi1)
        else:      # the predicted posteriors are not narrower than the prior: fall back to the plain product
            out.update(once=weighted, cov_once=out["cov_weighted"], phi_once=phi)
    return out


def synthetic():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, slip in (("conf_noslip", False), ("conf_slip", True)):
        cfg = load_config(f"configs/{name}.yaml")
        model = "slip" if slip else "noslip"
        R = cfg["geometry"]["R"]
        nets, var = load_nets(name), load_var(name)
        prior = prior_from_config(cfg)
        rng = derive_rng(cfg["seed"], "multi_profile_fluids")
        for f_id, fl in enumerate(_fluids(cfg, rng, slip)):
            true = (fl["tau_y"], fl["K"], fl["n"])
            tws = [p[0] for p in fl["profiles"]]
            U = []
            for j, (tw, phi, uc) in enumerate(fl["profiles"]):
                th = np.array([[fl["tau_y"] / tw, fl["n"], np.log(fl["K"] / tw)] + ([phi] if slip else [])])
                v = get_spec(model)["fn"](X8, th)[0][0] * R
                U.append(v + derive_rng(cfg["seed"], "multi_profile_noise", f_id, j).normal(0, NOISE * uc, 8))
            U = np.array(U)
            th, sig, C = predict(name, U, np.full(J, R), nets, var, full=True)
            pl = pool(th, C, tws, prior)
            per, mean, weighted, once = pl["per"], pl["mean"], pl["weighted"], pl["once"]
            phi_true = np.array([true[0], np.log(true[1]), true[2]])
            z_w = (pl["phi_weighted"] - phi_true) / np.sqrt(np.diag(pl["cov_weighted"]))
            z_o = (pl["phi_once"] - phi_true) / np.sqrt(np.diag(pl["cov_once"]))
            single = [flow_curve_log_rms(*per[j], *true, tws[j])[0] for j in range(J)]
            G = [ph.pressure_gradient_from_wall_stress(tw, R) for tw in tws]
            jl = fit_material([(X8, U[j], G[j]) for j in range(J)], R, slip=slip,
                              rng=derive_rng(cfg["seed"], "multi_profile_joint", f_id))
            jm = fit_material([(X8, U[j], G[j]) for j in range(J)], R, slip=slip, prior=prior,
                              rng=derive_rng(cfg["seed"], "multi_profile_joint_map", f_id))
            rows.append(dict(generator=name, fluid=f_id, single_profile=float(np.median(single)),
                             pooled_mean=_score(mean, true, tws), pooled_weighted=_score(weighted, true, tws),
                             joint_ls=_score((jl["tau_y"], jl["K"], jl["n"]), true, tws),
                             joint_map=_score((jm["tau_y"], jm["K"], jm["n"]), true, tws),
                             pooled_once=_score(once, true, tws), tau_y_rel_once=abs(once[0] / true[0] - 1),
                             **{f"z_weighted_{k}": z_w[i] for i, k in enumerate(("tau_y", "lnK", "n"))},
                             **{f"z_once_{k}": z_o[i] for i, k in enumerate(("tau_y", "lnK", "n"))},
                             tau_y_rel_single=float(np.median(np.abs(per[:, 0] / true[0] - 1))),
                             tau_y_rel_pooled=abs(weighted[0] / true[0] - 1), tau_y_rel_joint_ls=abs(jl["tau_y"] / true[0] - 1),
                             tau_y_rel_joint_map=abs(jm["tau_y"] / true[0] - 1),
                             beta_min=min(true[0] / t for t in tws), beta_max=max(true[0] / t for t in tws)))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "synthetic_per_fluid.csv", index=False)
    cols = ["single_profile", "pooled_mean", "pooled_weighted", "pooled_once", "joint_ls", "joint_map", "tau_y_rel_single",
            "tau_y_rel_pooled", "tau_y_rel_once", "tau_y_rel_joint_ls", "tau_y_rel_joint_map"]
    s = d.groupby("generator")[cols].agg(["median", lambda e: np.mean(e > 0.1)])
    s.to_csv(OUT / "synthetic_summary.csv")
    cov = []
    for gen, q in d.groupby("generator"):      # coverage of the pooled Gaussian's own 50 % and 90 % intervals
        for kind in ("weighted", "once"):
            for k in ("tau_y", "lnK", "n"):
                z = q[f"z_{kind}_{k}"].abs()
                cov.append(dict(generator=gen, pooling=kind, parameter=k, coverage50=float(np.mean(z <= 0.6745)),
                                coverage90=float(np.mean(z <= 1.6449)), sd_of_z=float(q[f"z_{kind}_{k}"].std())))
    cov = pd.DataFrame(cov)
    cov.to_csv(OUT / "synthetic_pooled_coverage.csv", index=False)
    print(cov.round(3).to_string(index=False))
    pd.set_option("display.width", 220)
    print(s.round(4).to_string())


# ---------------------------------------------------------------------------------------------------------------
def experimental():
    OUT.mkdir(parents=True, exist_ok=True)
    real = pd.DataFrame(real_inputs())
    real["fluid"] = real.material_id.str.replace("GB_", "", regex=False)
    nets = {n_: load_nets(n_) for n_ in ("conf_noslip", "conf_slip")}
    var = {n_: load_var(n_) for n_ in ("conf_noslip", "conf_slip")}
    rows = []
    for fluid, g in real.groupby("fluid"):
        if len(g) < 2:
            continue
        true = (g.tau_y.iloc[0], g.K.iloc[0], g.n.iloc[0])
        R = g.R.iloc[0]
        tws = g.tau_w.values
        U = np.stack(g.u.values)
        for name, slip, inputs in (("conf_slip", True, "raw"), ("conf_noslip", False, "raw"),
                                   ("conf_noslip", False, "wall velocity subtracted")):
            Ui = U - U[:, -1:] if inputs != "raw" else U
            th, sig, C = predict(name, Ui, np.full(len(g), R), nets[name], var[name], full=True)
            pl = pool(th, C, tws, prior_from_config(load_config(f"configs/{name}.yaml")))
            per, mean, weighted, once = pl["per"], pl["mean"], pl["weighted"], pl["once"]
            single = float(np.median([flow_curve_log_rms(*per[j], *true, tws[j])[0] for j in range(len(g))]))
            G = [ph.pressure_gradient_from_wall_stress(tw, R) for tw in tws]
            jl = fit_material([(X8, Ui[j], G[j]) for j in range(len(g))], R, slip=slip,
                              rng=derive_rng(20261029, "multi_profile_exp", fluid, name, inputs))
            jm = fit_material([(X8, Ui[j], G[j]) for j in range(len(g))], R, slip=slip,
                              prior=prior_from_config(load_config(f"configs/{name}.yaml")),
                              rng=derive_rng(20261121, "multi_profile_exp_map", fluid, name, inputs))
            rows.append(dict(fluid=fluid, lab=g.lab.iloc[0], profiles=len(g), model="slip" if slip else "noslip",
                             inputs=inputs, single_profile_median=single, pooled_mean=_score(mean, true, tws),
                             pooled_weighted=_score(weighted, true, tws),
                             joint_ls=_score((jl["tau_y"], jl["K"], jl["n"]), true, tws),
                             joint_map=_score((jm["tau_y"], jm["K"], jm["n"]), true, tws),
                             tau_y_ref=true[0], n_ref=true[2], single_tau_y_median=float(np.median(per[:, 0])),
                             joint_tau_y=jl["tau_y"], joint_K=jl["K"], joint_n=jl["n"], joint_rmse_rel=jl["rmse_rel"],
                             joint_map_tau_y=jm["tau_y"], joint_map_K=jm["K"], joint_map_n=jm["n"],
                             joint_map_rmse_rel=jm["rmse_rel"],
                             weighted_tau_y=weighted[0], weighted_K=weighted[1], weighted_n=weighted[2],
                             pooled_once=_score(once, true, tws), once_tau_y=once[0], once_K=once[1], once_n=once[2]))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "experimental_by_fluid.csv", index=False)
    pd.set_option("display.width", 240)
    print(d.drop(columns=["joint_K", "joint_n", "joint_map_K", "joint_map_n", "weighted_K", "weighted_n", "lab",
                          "pooled_mean", "joint_rmse_rel", "joint_map_rmse_rel", "n_ref", "once_K", "once_n"]).round(3).to_string(index=False))


def tube():
    """Classical tube viscometry on the measured fluids: no velocity profile, only the flow rate (the integral of
    the digitized profile) at each pressure gradient, fitted with the Herschel-Bulkley flow-rate relation without slip.
    Fluids with at least four profiles and a measured pressure drop (data sets A and C)."""
    from scipy.optimize import least_squares

    from src.expert_checks import measured
    OUT.mkdir(parents=True, exist_ok=True)
    xs = np.linspace(0.0, 1.0, 801)
    rows = []
    by = {}
    for p in measured():
        if p["set"] in ("A", "C"):
            by.setdefault(p["material_id"].replace("GB_", ""), []).append(p)
    for fluid, ps_ in by.items():
        if len(ps_) < 4:
            continue
        R = ps_[0]["R"]
        tws = np.array([p["tau_w"] for p in ps_])
        U = np.array([2.0 * np.trapezoid(p["u"](xs) * xs, xs) for p in ps_])
        true = (ps_[0]["ty"], ps_[0]["K"], ps_[0]["n"])

        def res(q):
            ty = min(q[0], 0.999 * tws.min())
            um = ph.hb_bulk_velocity(ty, np.exp(q[1]), q[2], R, 2.0 * tws / R)
            return np.log(np.maximum(um, 1e-300)) - np.log(U)
        best = None
        rng = derive_rng(20261121, "tube_viscometry", fluid)
        lo, hi = np.array([0.0, np.log(0.01), 0.2]), np.array([0.999 * tws.min(), np.log(100.0), 1.2])
        for k in range(8):
            q0 = lo + (0.5 if k == 0 else rng.uniform(0.05, 0.95, 3)) * (hi - lo)
            r = least_squares(res, q0, bounds=(lo, hi), x_scale="jac", max_nfev=5000)
            if best is None or r.cost < best.cost:
                best = r
        est = (float(min(best.x[0], 0.999 * tws.min())), float(np.exp(best.x[1])), float(best.x[2]))
        rows.append(dict(fluid=fluid, set=ps_[0]["set"], profiles=len(ps_), err=_score(est, true, tws),
                         tau_y=est[0], K=est[1], n=est[2], tau_y_ref=true[0], n_ref=true[2],
                         rms_log_flow_rate_misfit=float(np.sqrt(np.mean(best.fun ** 2)))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "tube_viscometry.csv", index=False)
    pd.set_option("display.width", 200)
    print(d.round(3).to_string(index=False))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["bound", "synthetic", "experimental", "tube"])
    a = ap.parse_args(argv)
    {"bound": bound, "synthetic": synthetic, "experimental": experimental, "tube": tube}[a.part]()


if __name__ == "__main__":
    main()
