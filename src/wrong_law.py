"""Does the simulated benchmark favour the fits because the fluid follows the fitted law exactly?

python -m src.wrong_law

On the test sets of the paper the Herschel-Bulkley law is exact, for the fits and for the network alike. Here the
profiles are those of 500 Casson fluids without slip (m = 8, 1 % noise; src.detector_check.generate with its random
stream, so the profiles are the ones of the detector study), and every estimator still assumes the Herschel-Bulkley
law: least squares, the MAP fit with the Gaussian prior, the network trained on the no-slip prior (the average of
its three copies), and the mean and the mode of the exact posterior under that prior (src.posterior). Each estimate
is scored against the true Casson flow curve over the two decades of shear rate below the wall value, and by how well
it reproduces the measured profile.

Outputs: results/wrong_law/per_case.csv and summary.csv.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import posterior as po
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import load_nets, predict_and_residual, relative_misfit
from src.detector_check import NOISE, X8, flow_error_casson, generate
from src.eval_map import prior_from_config
from src.fit_nls import box_arrays, fit_profile
from src.generalization import summarize
from src.models import get_spec

OUT = ROOT / "results" / "wrong_law"
_W = {}


def _profiles(cfg):
    return generate(cfg, "casson", derive_rng(cfg["seed"], "detector_check"))


def _init():
    cfg = load_config("configs/conf_noslip.yaml")
    pool = po.prior_pool(cfg, po.N_POOL, derive_rng(cfg["seed"], "wrong_law_pool"))
    _W.update(cfg=cfg, U=_profiles(cfg)[0], pool=pool, pool_v=get_spec("noslip")["fn"](X8, pool)[0])


def _posterior(i):
    """Mean, mode and effective sample size of the exact posterior of profile i under the Herschel-Bulkley model."""
    cfg = _W["cfg"]
    try:
        r = po.sample_posterior(cfg, X8, _W["U"][i] / cfg["geometry"]["R"], NOISE,
                                derive_rng(cfg["seed"], "wrong_law_posterior", i), _W["pool"], _W["pool_v"])
        return np.r_[r["mean"], r["mode"], r["ess"]]
    except Exception:                                         # no parameter set of the prior is near the profile
        return np.full(7, np.nan)


def main(workers=2):
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/conf_noslip.yaml")
    R = cfg["geometry"]["R"]
    U, P = _profiles(cfg)
    lo, hi = box_arrays(cfg["theta_box"], "noslip")
    est = {"Network": predict_and_residual(load_nets("conf_noslip"), "noslip", X8, U, np.full(len(U), R))[0]}
    for meth, pr in (("LS", None), ("MAP, Gaussian prior", prior_from_config(cfg))):
        est[meth] = np.array([fit_profile(X8, U[i], R, lo, hi, cfg["nls"]["n_starts"], cfg["nls"]["max_nfev"],
                                          derive_rng(cfg["seed"], "wrong_law", meth, i), "noslip", prior=pr)["theta"]
                              for i in range(len(U))])
    with ProcessPoolExecutor(workers, initializer=_init) as ex:
        post = np.array(list(ex.map(_posterior, range(len(U)), chunksize=10)))
    ok = np.isfinite(post).all(axis=1)
    print(f"exact posterior: {ok.sum()} of {len(U)} profiles, median effective sample size {np.median(post[ok, 6]):.0f}")
    est["Posterior mean, exact prior"], est["MAP, exact prior"] = post[:, :3], post[:, 3:6]
    for m in est:                                             # all estimators on the profiles that have a posterior
        est[m] = np.where(ok[:, None], est[m], np.nan)
    beta = P[:, 0] / P[:, 2]                                  # plug radius of the Casson fluid, tau_c / tau_w
    per = pd.concat([pd.DataFrame(dict(method=m, profile=np.arange(len(U)), beta=beta, err=flow_error_casson(th, P),
                                       misfit=relative_misfit(X8, U / R, th, "noslip"), n_hat=th[:, 1]))[ok]
                     for m, th in est.items()], ignore_index=True)
    per.to_csv(OUT / "per_case.csv", index=False)
    rows = []
    for m, q in per.groupby("method", sort=False):
        rows.append(dict(method=m, **summarize(q.err.values), median_misfit=float(q.misfit.median()),
                         median_n=float(q.n_hat.median()), share_n_at_upper_prior=float((q.n_hat > 0.69).mean())))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
