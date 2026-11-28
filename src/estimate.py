"""Estimate a Herschel-Bulkley law from one measured velocity profile with the trained networks of the paper.

    from src.estimate import estimate
    out = estimate(u, R=0.0075, tau_w=5.3)        # u: eight velocities [m/s] at r/R = 0, 1/7, ..., 1

The function applies the network trained with wall slip (or without, slip=False), averaged over its three copies,
then does what the paper recommends for any such estimate: it computes the misfit between the measured profile and
the profile implied by the estimate and compares it with the alarm level found on simulated validation profiles, and
it runs a least-squares fit beside the network (and, with refine=True, a MAP fit started at the network's answer).
A large misfit, or a large difference between the network and the fit, is a reason not to trust the estimate. A small
misfit is not a proof that it is right (Section 4.5 of the paper).
"""
import json

import numpy as np

from src import physics as ph
from src.config import ROOT, load_config
from src.consistency_check import X8, load_nets, predict_and_residual, relative_misfit
from src.eval_map import prior_from_config
from src.fit_nls import box_arrays, fit_profile


def _law(theta, tau_w, u_center_noslip=None):
    ty, K, n = ph.physical_from_theta(theta[0], theta[1], theta[2], tau_w)
    out = dict(tau_y=float(ty), K=float(K), n=float(n))
    if len(theta) > 3 and u_center_noslip is not None:
        out["slip_velocity"] = float(theta[3] * u_center_noslip)
    return out


def estimate(u, R, tau_w, slip=True, refine=False):
    """u: eight velocities [m/s] at r/R = i/7 (axis to wall); R: pipe radius [m]; tau_w: wall shear stress [Pa].

    Returns a dict with the network's law (tau_y [Pa], K [Pa s^n], n and, with slip, the slip velocity [m/s]), the
    relative misfit of the profile it implies, the alarm level and whether it is exceeded, the least-squares law and,
    with refine=True, the MAP fit started at the network's answer.
    """
    u = np.asarray(u, dtype=float)
    if u.shape != (8,):
        raise ValueError("u must hold eight velocities at r/R = 0, 1/7, ..., 1")
    model = "slip" if slip else "noslip"
    name = f"conf_{model}"
    cfg = load_config(f"configs/{name}.yaml")
    nets = load_nets(name)
    theta, misfit = predict_and_residual(nets, model, X8, u[None, :], np.array([R]))
    theta, misfit = theta[0], float(misfit[0])
    alarm = json.loads((ROOT / "results" / "consistency" / "thresholds.json").read_text())[name]
    u0 = R * ph.hb_velocity_theta(0.0, theta[0], theta[1], theta[2])
    out = dict(network=_law(theta, tau_w, u0), misfit=misfit, alarm_level=float(alarm), alarm=bool(misfit > alarm))
    lo, hi = box_arrays(cfg["theta_box"], model)
    ls = fit_profile(X8, u, R, lo, hi, 3, cfg["nls"]["max_nfev"], np.random.default_rng(0), model)
    out["least_squares"] = dict(_law(ls["theta"], tau_w, R * ph.hb_velocity_theta(0.0, *ls["theta"][:3])),
                                misfit=float(relative_misfit(X8, u / R, ls["theta"][None, :], model)[0]))
    if refine:
        mp = fit_profile(X8, u, R, lo, hi, 1, cfg["nls"]["max_nfev"], None, model, prior=prior_from_config(cfg),
                         init=theta)
        out["map_fit"] = _law(mp["theta"], tau_w, R * ph.hb_velocity_theta(0.0, *mp["theta"][:3]))
    return out


if __name__ == "__main__":
    # a simulated profile with wall slip, 1 % noise
    R_, tw_ = 0.0075, 5.0
    truth = dict(tau_y=1.5, K=1.2, n=0.5)
    r = X8 * R_
    u_ = ph.hb_velocity_slip(r, truth["tau_y"], truth["K"], truth["n"], R_, 2 * tw_ / R_, u_slip=0.004)
    u_ = u_ + np.random.default_rng(1).normal(0.0, 0.01 * u_[0], 8)
    print("truth        ", truth)
    for k, v in estimate(u_, R_, tw_, slip=True, refine=True).items():
        print(f"{k:13s}", v)
