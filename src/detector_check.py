"""Does the self-consistency check do more than spot a nonzero wall velocity? (post hoc)

python -m src.detector_check

The no-slip model predicts zero velocity at the wall, and the profiles include a wall measurement, so for the slip
failure a trivial detector (is the measured wall velocity larger than noise?) could do the same job as the misfit check.
This script compares three detectors for the no-slip network (m = 8, 1 % noise), each with its alarm level set to the
99th percentile on the network's own synthetic validation data:

  misfit      r of Eq. (6): does the estimated rheology reproduce the measured profile?   (the paper's check)
  wall        measured wall velocity / measured maximum velocity
  input       Mahalanobis distance of the network's (standardized) input from the training inputs

on four synthetic test sets of 500 profiles each, generated with the training filters (laminar, measurable):

  in distribution   the conf_noslip test set
  wall slip         the conf_slip test set (slip phi ~ U(0, 2))
  Casson fluid      no slip, a different constitutive law: sqrt(tau) = sqrt(tau_c) + sqrt(eta_c * gamma_dot)
  n outside range   no slip, Herschel-Bulkley with n ~ U(0.75, 1.0) (training: 0.36-0.70)

and on the 35 measured profiles. Scores: flag rate, AUC against the in-distribution set, and the share of
estimates with flow-curve error > 10 % that are flagged. Outputs results/detector_check/*.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import load_nets, predict_and_residual, real_inputs
from src.data import load_observations
from src.metrics import flow_curve_log_rms, wall_shear_rate
from src.mlp import features

OUT = ROOT / "results" / "detector_check"
X8 = np.arange(8) / 7
NOISE = 0.01
N_SET = 500


def auc(neg, pos):
    """P(score of a positive > score of a negative), ties counted half."""
    allv = np.r_[neg, pos]
    ranks = pd.Series(allv).rank().values
    rp = ranks[len(neg):]
    return float((rp.sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def generate(cfg, kind, rng):
    """Synthetic no-slip test profiles for a mismatch scenario, with the training filters. Returns velocities [m/s] at X8
    (noisy), R, tau_w and a function giving the true log flow curve on a shear-rate grid."""
    R, rho = cfg["geometry"]["R"], cfg["fluid"]["rho"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    out = []
    while len(out) < N_SET:
        b = 4000
        beta = rng.uniform(0.05, 0.85, b)
        if kind == "casson":
            tc = rng.uniform(0.4, 2.0, b)
            eta = np.exp(rng.uniform(np.log(0.005), np.log(0.5), b))  # Casson viscosity [Pa s]
            tw = tc / beta
            xx = X8[None, :]
            xe = np.maximum(xx, beta[:, None])

            def vel(xe, tw=tw, tc=tc, eta=eta):
                tw_, tc_, eta_ = tw[:, None], tc[:, None], eta[:, None]
                return R / eta_ * (tw_ * (1 - xe ** 2) / 2 - 4 / 3 * np.sqrt(tw_ * tc_) * (1 - xe ** 1.5) + tc_ * (1 - xe))
            u = vel(xe)
            uc = u[:, 0]
            xg = np.linspace(0, 1, 401)[None, :]
            ub = 2 * np.trapezoid(vel(np.maximum(xg, beta[:, None])) * xg, xg, axis=1)
            params = np.c_[tc, eta, tw]
        else:  # Herschel-Bulkley outside the training range of n
            ty = rng.uniform(0.4, 2.0, b)
            K = np.exp(rng.uniform(np.log(0.2), np.log(2.05), b))
            n = rng.uniform(0.75, 1.0, b)
            tw = ty / beta
            G = ph.pressure_gradient_from_wall_stress(tw, R)
            u = ph.hb_velocity(X8[None, :] * R, ty[:, None], K[:, None], n[:, None], R, G[:, None])
            uc = u[:, 0]
            ub = ph.hb_bulk_velocity(ty, K, n, R, G)
            params = np.c_[ty, K, n, tw]
        ok = (ph.reynolds_metzner_reed(ub, tw, rho) <= cfg["fluid"]["Re_MR_max"]) & (uc >= lo_u) & (uc <= hi_u)
        for i in np.flatnonzero(ok):
            if len(out) < N_SET:
                noisy = u[i] + NOISE * uc[i] * rng.standard_normal(len(X8))
                out.append((noisy, params[i]))
    U = np.array([o[0] for o in out])
    P = np.array([o[1] for o in out])
    return U, P


def flow_error_casson(th, P):
    """RMS log error between the estimated HB curve and the true Casson curve over [gw/100, gw]."""
    tc, eta, tw = P[:, 0], P[:, 1], P[:, 2]
    gw = (np.sqrt(tw) - np.sqrt(tc)) ** 2 / eta
    g = gw[:, None] * 10.0 ** np.linspace(-2, 0, 50)[None, :]
    t_true = (np.sqrt(tc)[:, None] + np.sqrt(eta[:, None] * g)) ** 2
    ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], tw)
    t_hat = ty[:, None] + K[:, None] * g ** n[:, None]
    return np.sqrt(np.mean(np.log(t_hat / t_true) ** 2, axis=1))


TH_SD = None  # training-set standard deviation of theta, set in main()


def scores(nets, U, R, train_mu, train_icov):
    """misfit, wall-velocity ratio, input (Mahalanobis) distance and ensemble spread (disagreement of the three
    trained copies, RMS over parameters of their standard deviation in units of the training spread)."""
    th, r = predict_and_residual(nets, "noslip", X8, U, R)
    wall = np.abs(U[:, -1]) / np.max(np.abs(U), axis=1)
    X, _, _ = features(X8, U, R)
    Z = nets[0][1](X) - train_mu
    dm = np.sqrt(np.einsum("ij,jk,ik->i", Z, train_icov, Z))
    ths = np.stack([net.forward(std(X))[0] for net, std in nets])  # (seeds, B, 3)
    spread = np.sqrt(np.mean((ths.std(0) / TH_SD) ** 2, axis=1))
    return th, r, wall, dm, spread


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/conf_noslip.yaml")
    nets = load_nets("conf_noslip")
    tr = load_observations(cfg, "train", 8, NOISE)
    global TH_SD
    TH_SD = tr.conds[["beta", "n", "kappa"]].values.std(0)
    Xtr, _, _ = features(X8, tr.u_noisy, tr.conds.R.values)
    Ztr = nets[0][1](Xtr)
    mu, icov = Ztr.mean(0), np.linalg.pinv(np.cov(Ztr.T))
    val = load_observations(cfg, "val", 8, NOISE)
    _, r_v, w_v, d_v, e_v = scores(nets, val.u_noisy, val.conds.R.values, mu, icov)
    thr = dict(misfit=float(np.quantile(r_v, 0.99)), wall=float(np.quantile(w_v, 0.99)), input=float(np.quantile(d_v, 0.99)),
               ensemble=float(np.quantile(e_v, 0.99)))

    sets = {}
    for gen, label in (("conf_noslip", "in distribution"), ("conf_slip", "wall slip")):
        o = load_observations(load_config(f"configs/{gen}.yaml"), "test", 8, NOISE)
        th, r, w, dm, es = scores(nets, o.u_noisy, o.conds.R.values, mu, icov)
        c = o.conds
        ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], c.tau_w.values)
        err = flow_curve_log_rms(ty, K, n, c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)
        sets[label] = pd.DataFrame(dict(misfit=r, wall=w, input=dm, ensemble=es, err=err))
    rng = derive_rng(cfg["seed"], "detector_check")
    for kind, label in (("casson", "Casson fluid"), ("hb_n_high", "n outside range")):
        U, P = generate(cfg, kind, rng)
        Rv = np.full(len(U), cfg["geometry"]["R"])
        th, r, w, dm, es = scores(nets, U, Rv, mu, icov)
        if kind == "casson":
            err = flow_error_casson(th, P)
        else:
            ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], P[:, 3])
            err = flow_curve_log_rms(ty, K, n, P[:, 0], P[:, 1], P[:, 2], P[:, 3])
        sets[label] = pd.DataFrame(dict(misfit=r, wall=w, input=dm, ensemble=es, err=err))

    per = pd.concat([d.assign(scenario=k) for k, d in sets.items()], ignore_index=True)
    per.to_csv(OUT / "synthetic_scores.csv", index=False)
    rows = []
    ref = sets["in distribution"]
    for k, d in sets.items():
        big = d.err > 0.10
        for det in ("misfit", "wall", "input", "ensemble"):
            f = d[det] > thr[det]
            rows.append(dict(scenario=k, detector=det, flag_rate=float(f.mean()),
                             auc_vs_in_distribution=np.nan if k == "in distribution" else auc(ref[det].values, d[det].values),
                             n_err_gt_10pct=int(big.sum()),
                             share_of_err_gt_10pct_flagged=float(f[big].mean()) if big.any() else np.nan,
                             median_err=float(d.err.median())))
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "synthetic_summary.csv", index=False)

    real = []
    for p in real_inputs():
        U = p["u"][None, :]
        _, r, w, dm, es = scores(nets, U, np.array([p["R"]]), mu, icov)
        real.append(dict(lab=p["lab"], profile_id=p["profile_id"], misfit=float(r[0]), wall=float(w[0]), input=float(dm[0]),
                         ensemble=float(es[0])))
    real = pd.DataFrame(real)
    for det in ("misfit", "wall", "input", "ensemble"):
        real[f"{det}_flag"] = real[det] > thr[det]
    real.to_csv(OUT / "real_scores.csv", index=False)
    json.dump(thr, open(OUT / "thresholds.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print("thresholds:", {k: round(v, 4) for k, v in thr.items()})
    print(summ.round(3).to_string())
    print(real.groupby("lab")[["misfit_flag", "wall_flag", "input_flag", "ensemble_flag"]].agg(["sum", "size"]).to_string())


def fit_based():
    """Checks that use a fit as well as the network (python -m src.detector_check fit).

    The misfit check of the paper asks whether the network's estimate reproduces the profile. Its alarm level is set
    by the network's own approximation error and is several times the noise. Three checks that add one or two
    least-squares fits are tested on the same synthetic sets:

      LS misfit        relative misfit of a free least-squares fit of the no-slip model: can ANY Herschel-Bulkley law
                       reproduce the profile to within the noise?
      range conflict   chi-square of the best fit restricted to the training ranges of beta and n, minus the chi-square of
                       the free fit (noise 1 % of the maximum velocity): does the profile ask for parameters outside the
                       range the network was trained on?
      network vs LS    RMS log difference between the network's flow curve and the free fit's, over the two decades below
                       the wall shear rate of the fit.

    Alarm levels: 99th percentile on the network's synthetic validation data, as for the other detectors.
    Outputs results/detector_check/fit_based_scores.csv and fit_based_summary.csv (with exact binomial intervals)."""
    from scipy.stats import beta as beta_dist

    from src.fit_nls import box_arrays, fit_profile
    cfg = load_config("configs/conf_noslip.yaml")
    nets = load_nets("conf_noslip")
    R = cfg["geometry"]["R"]
    lo, hi = box_arrays(cfg["theta_box"], "noslip")
    lo_r, hi_r = lo.copy(), hi.copy()
    lo_r[0], hi_r[0] = cfg["prior"]["beta"]["low"], cfg["prior"]["beta"]["high"]
    lo_r[1], hi_r[1] = cfg["prior"]["n"]["low"], cfg["prior"]["n"]["high"]

    def checks(U, tag):
        th_net, _ = predict_and_residual(nets, "noslip", X8, U, np.full(len(U), R))
        out = []
        for i in range(len(U)):
            rng = derive_rng(cfg["seed"], "fit_based", tag, i)
            free = fit_profile(X8, U[i], R, lo, hi, 3, cfg["nls"]["max_nfev"], rng, "noslip")
            rest = fit_profile(X8, U[i], R, lo_r, hi_r, 3, cfg["nls"]["max_nfev"], rng, "noslip")
            v = U[i] / R
            sig = NOISE * np.max(np.abs(v))
            m_free = relative_misfit_single(v, free["theta"])
            chi_f = len(X8) * (m_free * np.max(np.abs(v)) / sig) ** 2
            chi_r = len(X8) * (relative_misfit_single(v, rest["theta"]) * np.max(np.abs(v)) / sig) ** 2
            b, n, k = free["theta"]
            gw = (max(1.0 - b, 1e-9) / np.exp(k)) ** (1.0 / n)
            g = gw * 10.0 ** np.linspace(-2.0, 0.0, 50)
            tn = th_net[i]
            d = np.sqrt(np.mean(np.log((tn[0] + np.exp(tn[2]) * g ** tn[1]) / (b + np.exp(k) * g ** n)) ** 2))
            out.append((m_free, chi_r - chi_f, d))
        return np.array(out)

    def relative_misfit_single(v, th):
        from src.models import get_spec
        vh = get_spec("noslip")["fn"](X8, np.asarray(th)[None, :])[0][0]
        return float(np.sqrt(np.mean((v - vh) ** 2)) / np.max(np.abs(v)))

    val = load_observations(cfg, "val", 8, NOISE)
    cv = checks(val.u_noisy, "val")
    names = ("ls_misfit", "range_conflict", "net_vs_ls")
    thr = {k: float(np.quantile(cv[:, j], 0.99)) for j, k in enumerate(names)}
    stored = pd.read_csv(OUT / "synthetic_scores.csv")
    sets = {}
    for gen, label in (("conf_noslip", "in distribution"), ("conf_slip", "wall slip")):
        sets[label] = load_observations(load_config(f"configs/{gen}.yaml"), "test", 8, NOISE).u_noisy
    rng = derive_rng(cfg["seed"], "detector_check")      # the same stream as main(): identical test sets
    for kind, label in (("casson", "Casson fluid"), ("hb_n_high", "n outside range")):
        sets[label] = generate(cfg, kind, rng)[0]
    rows, per = [], []
    for label, U in sets.items():
        c = checks(U, label)
        q = stored[stored.scenario == label].reset_index(drop=True)
        d = pd.DataFrame(dict(scenario=label, err=q.err.values, **{k: c[:, j] for j, k in enumerate(names)}))
        per.append(d)
        big = (d.err > 0.10).values
        flags = {k: (d[k] > thr[k]).values for k in names}
        flags["range_conflict_or_net_vs_ls"] = flags["range_conflict"] | flags["net_vs_ls"]
        for k, f in flags.items():
            nb, kb = int(big.sum()), int(f[big].sum())
            lo_, hi_ = (beta_dist.ppf(0.025, kb, nb - kb + 1) if kb > 0 else 0.0,
                        beta_dist.ppf(0.975, kb + 1, nb - kb) if kb < nb else 1.0) if nb else (np.nan, np.nan)
            rows.append(dict(scenario=label, detector=k, flag_rate=float(f.mean()), n_err_gt_10pct=nb,
                             n_large_flagged=kb, share_of_err_gt_10pct_flagged=kb / nb if nb else np.nan,
                             ci_lo=lo_, ci_hi=hi_, median_score=float(np.median(d[k])) if k in d else np.nan))
    pd.concat(per, ignore_index=True).to_csv(OUT / "fit_based_scores.csv", index=False)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "fit_based_summary.csv", index=False)
    json.dump(thr, open(OUT / "fit_based_thresholds.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print("alarm levels:", {k: round(v, 4) for k, v in thr.items()})
    print(summ.round(3).to_string(index=False))


if __name__ == "__main__":
    import sys
    fit_based() if sys.argv[1:] == ["fit"] else main()
