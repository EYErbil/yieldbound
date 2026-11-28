"""One table for the measured profiles: every estimator, one protocol, and more than one score.

python -m src.measured_summary

The measured-profile results of the paper are assembled here from the stored predictions, with two rules.

1. One protocol. "The network" is the average of the three trained copies (averaged in beta, n, kappa), as on the
   synthetic test sets. The errors of the individual copies are kept as a separate column, because their spread is
   itself informative.
2. More than the flow-curve error. A flow-curve error is small whenever the estimate passes through the right stresses
   over the range the pipe probes, and the wall shear stress, which is measured, pins that range. An estimate can
   therefore score well with the wrong parameters. For each estimate the table also gives the yield stress, the flow
   index, the misfit of the profile it implies (RMS over the eight points, relative to the maximum velocity) and the
   mean signed log-stress difference from the rheometer law.

Estimators (m = 8): the two networks; the no-slip network after subtracting the measured wall velocity; least squares
and the MAP fit (Gaussian prior, assumed noise 1 %) with either model; the MAP fit with the slip model and an assumed
noise of 3 %; the exact posterior mean under the slip training model (src.bayes_measured); the gradient method; and the
mean of the training prior, which uses no velocity data at all.

Outputs: results/measured/per_profile.csv, by_fluid.csv and by_fluid_wide.csv.
"""
import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import X8, load_nets, relative_misfit
from src.eval_map import prior_from_config
from src.expert_checks import measured
from src.fit_nls import box_arrays, fit_profile
from src.metrics import flow_curve_log_rms, wall_shear_rate
from src.mlp import features

OUT = ROOT / "results" / "measured"
BOX = {"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0], "phi": [0.0, 3.0]}
FLUIDS = ["F1", "F2", "F3", "P1", "P2", "C1", "C2", "C3"]


def _scores(p, th, model, u=None):
    """Flow-curve error, signed log-stress bias and profile misfit of theta = (beta, n, kappa[, phi])."""
    u = p["u8"] if u is None else u
    ty, K, n = ph.physical_from_theta(th[0], th[1], th[2], p["tau_w"])
    err = float(flow_curve_log_rms(ty, K, n, p["ty"], p["K"], p["n"], p["tau_w"])[0])
    gw = float(wall_shear_rate(p["ty"], p["K"], p["n"], p["tau_w"]))
    gd = gw * 10.0 ** np.linspace(-2.0, 0.0, 50)
    bias = float(np.mean(np.log((ty + K * gd ** n) / (p["ty"] + p["K"] * gd ** p["n"]))))
    if model is None:
        mis = np.nan
    else:
        mis = float(relative_misfit(X8, u / p["R"], np.asarray(th)[None, :4 if model == "slip" else 3], model)[0])
    return dict(tau_y_hat=float(ty), K_hat=float(K), n_hat=float(n), phi_hat=float(th[3]) if len(th) > 3 else 0.0,
                err=err, bias=bias, misfit=mis)


def _theta(row, tau_w):
    return np.array([row.tau_y_hat / tau_w, row.n_hat, np.log(row.K_hat / tau_w),
                     row.phi_hat if np.isfinite(getattr(row, "phi_hat", np.nan)) else 0.0])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    prof = measured()
    for p in prof:
        p["u8"] = p["u"](X8)
        p["fluid"] = p["material_id"].replace("GB_", "")
    cfgs = {m: load_config(f"configs/conf_{m}.yaml") for m in ("noslip", "slip")}
    nets = {m: load_nets(f"conf_{m}") for m in cfgs}
    priors = {m: prior_from_config(c) for m, c in cfgs.items()}
    stored = pd.concat([pd.read_csv(ROOT / "results" / "real" / "experimental_predictions.csv"),
                        pd.read_csv(ROOT / "results" / "real_lab2" / "peixinho_predictions.csv"),
                        pd.read_csv(ROOT / "results" / "real_lab3" / "predictions.csv")], ignore_index=True)
    stored = stored[stored.inputs == "m8"]
    removal = pd.read_csv(ROOT / "results" / "real" / "slip_removal.csv")
    removal = removal[removal.inputs == "wall velocity removed"]
    grad = pd.read_csv(ROOT / "results" / "expert" / "gradient_measured.csv")
    grad = grad[grad.m == 8].set_index("profile_id")
    post = pd.read_csv(ROOT / "results" / "bayes_measured" / "per_profile.csv")
    fits = {"LS, slip model": ("NLS per-profile (slip)", "slip"), "MAP, slip model": ("MAP-NLS (slip prior)", "slip"),
            "LS, no-slip model": ("NLS per-profile (noslip)", "noslip"),
            "MAP, no-slip model": ("MAP-NLS (noslip prior)", "noslip")}
    rows = []

    def add(p, method, th, model, u=None, **extra):
        rows.append(dict(set=p["set"], fluid=p["fluid"], profile_id=p["profile_id"], method=method, tau_w=p["tau_w"],
                         tau_y_ref=p["ty"], n_ref=p["n"], **_scores(p, th, model, u), **extra))

    for p in prof:
        u8, sub = p["u8"], p["u8"] - p["u8"][-1]
        for model in ("noslip", "slip"):
            X, _, _ = features(X8, u8[None, :], np.array([p["R"]]))
            copies = np.array([net.forward(std(X))[0][0] for net, std in nets[model]])
            name = "No-slip network" if model == "noslip" else "Slip network"
            add(p, name, copies.mean(0), model,
                err_copies_mean=float(np.mean([_scores(p, c, model)["err"] for c in copies])),
                n_copies_min=float(copies[:, 1].min()), n_copies_max=float(copies[:, 1].max()))
            mth = pd.read_csv(ROOT / "data" / "synthetic" / cfgs[model]["name"] / "conditions.csv")
            mth = mth[mth.split == "train"][["beta", "n", "kappa"]].mean().values
            add(p, f"Prior mean, no data ({'slip' if model == 'slip' else 'no-slip'} prior)", mth, None)
        if p["set"] == "A":   # the same no-slip estimators on the profile with its wall velocity subtracted
            X, _, _ = features(X8, sub[None, :], np.array([p["R"]]))
            copies = np.array([net.forward(std(X))[0][0] for net, std in nets["noslip"]])
            add(p, "No-slip network, wall velocity subtracted", copies.mean(0), "noslip", u=sub,
                err_copies_mean=float(np.mean([_scores(p, c, "noslip", sub)["err"] for c in copies])))
            for meth, lab in (("curve fit, no-slip model", "LS, no-slip model, wall velocity subtracted"),
                              ("MAP fit, no-slip model", "MAP, no-slip model, wall velocity subtracted")):
                r = removal[(removal.method == meth) & (removal.profile_id == p["profile_id"])].iloc[0]
                add(p, lab, _theta(r, p["tau_w"]), "noslip", u=sub)
        for lab, (meth, model) in fits.items():
            r = stored[(stored.method == meth) & (stored.profile_id == p["profile_id"])].iloc[0]
            th = _theta(r, p["tau_w"])
            lo, hi = box_arrays(BOX, model)
            d = 4 if model == "slip" else 3
            span = hi - lo
            on_bound = bool(np.any((th[:d] - lo < 2e-3 * span) | (hi - th[:d] < 2e-3 * span)))
            add(p, lab, th, model, on_bound=on_bound)
        # MAP with the slip model and an assumed noise of 3 % (the misfit of the slip-model fits is 1-4 %)
        lo, hi = box_arrays(BOX, "slip")
        r3 = fit_profile(X8, u8, p["R"], lo, hi, 3, 2000, derive_rng(20261121, "map_sigma3", p["profile_id"]), "slip",
                         prior=dict(priors["slip"], noise_rel=0.03))
        add(p, "MAP, slip model, assumed noise 3 %", r3["theta"], "slip")
        q = post[(post.profile_id == p["profile_id"]) & (post.model == "slip") & (post.inputs == "as measured")].iloc[0]
        add(p, "Exact posterior mean, slip model", np.array([q.pm_beta, q.pm_n, q.pm_kappa, q.pm_phi]), "slip",
            dist_network=float(q.dist_network_to_posterior_mean))
        g = grad.loc[p["profile_id"]]
        if np.isfinite(g.tau_y_hat):
            add(p, "Gradient method", np.array([g.tau_y_hat / p["tau_w"], g.n_hat, np.log(g.K_hat / p["tau_w"])]), None)
        else:
            rows.append(dict(set=p["set"], fluid=p["fluid"], profile_id=p["profile_id"], method="Gradient method",
                             tau_w=p["tau_w"], tau_y_ref=p["ty"], n_ref=p["n"], err=np.inf))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_profile.csv", index=False)

    def agg(g):
        return pd.Series(dict(profiles=len(g), err=g.err.median(), err_copies_mean=g.err_copies_mean.median(),
                              tau_y_ratio=(g.tau_y_hat / g.tau_y_ref).median(), n_hat=g.n_hat.median(),
                              n_ref=g.n_ref.iloc[0], misfit=g.misfit.median(), bias=g.bias.median(),
                              on_bound=g.on_bound.mean() if g.on_bound.notna().any() else np.nan))
    by = d.groupby(["method", "fluid"], sort=False).apply(agg, include_groups=False).reset_index()
    by.to_csv(OUT / "by_fluid.csv", index=False)
    wide = by.pivot(index="method", columns="fluid", values="err").reindex(columns=FLUIDS)
    wide.to_csv(OUT / "by_fluid_wide.csv")
    pd.set_option("display.width", 250)
    print((100 * wide).round(1).to_string())
    for col in ("tau_y_ratio", "n_hat", "misfit", "bias"):
        print("\n", col)
        print(by.pivot(index="method", columns="fluid", values=col).reindex(columns=FLUIDS).round(3).to_string())


if __name__ == "__main__":
    main()
