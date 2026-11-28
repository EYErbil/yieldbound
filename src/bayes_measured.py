"""Exact Bayesian inference on the measured profiles, under the networks' training models.

python -m src.bayes_measured [--workers 8]

On synthetic test profiles the network reproduces the exact posterior mean (src.bayes_reference, src.bayes_agreement).
Does it also do so on measured profiles, which no simulation produced? For each of the 35 measured profiles (eight
points, as everywhere) and for each training model (no slip, slip) this script computes the exact posterior under the
training prior and noise model (src.posterior) and compares

  the posterior mean and mode with the rheometer law (flow-curve error, as for every other estimator), and
  the network's flow curve with the posterior-mean flow curve (their RMS log difference over the scoring range).

For data set A the no-slip model is also given the profiles with the measured wall velocity subtracted.
A profile can lie outside the support of the training prior (for example a centreline velocity above the range used in
training). The posterior then sits on the edge of the support; the script records the misfit of the posterior-mean
profile so that such cases can be recognised.

Outputs: results/bayes_measured/per_profile.csv and by_fluid.csv.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from src import physics as ph
from src import posterior as po
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import X8, load_nets, real_inputs, relative_misfit
from src.metrics import flow_curve_log_rms, wall_shear_rate
from src.mlp import features
from src.models import get_spec

OUT = ROOT / "results" / "bayes_measured"
NOISE = 0.01
MODELS = {"noslip": "conf_noslip", "slip": "conf_slip"}
_W = {}


def _init():
    for model, name in MODELS.items():
        cfg = load_config(f"configs/{name}.yaml")
        pool = po.prior_pool(cfg, po.N_POOL, derive_rng(cfg["seed"], "posterior_pool", name))
        _W[model] = dict(cfg=cfg, pool=pool, pool_v=get_spec(model)["fn"](X8, pool)[0], nets=load_nets(name))


def curve_distance(th_a, th_b, p):
    """RMS log difference of two flow curves over the two decades below the rheometer's wall shear rate."""
    gw = float(wall_shear_rate(p["tau_y"], p["K"], p["n"], p["tau_w"]))
    gd = gw * 10.0 ** np.linspace(-2.0, 0.0, 50)

    def tau(t):
        return t[0] * p["tau_w"] + np.exp(t[2]) * p["tau_w"] * gd ** t[1]
    return float(np.sqrt(np.mean(np.log(tau(th_a) / tau(th_b)) ** 2)))


def err(th, p):
    ty, K, n = ph.physical_from_theta(th[0], th[1], th[2], p["tau_w"])
    return float(flow_curve_log_rms(ty, K, n, p["tau_y"], p["K"], p["n"], p["tau_w"])[0])


def _one(job):
    p, model, inputs = job
    w = _W[model]
    u = p["u"] - p["u"][-1] if inputs == "wall velocity subtracted" else p["u"]
    v = u / p["R"]
    rng = derive_rng(w["cfg"]["seed"], "posterior_measured", model, inputs, p["profile_id"])
    r = po.sample_posterior(w["cfg"], X8, v, NOISE, rng, w["pool"], w["pool_v"])
    X, _, _ = features(X8, u[None, :], np.array([p["R"]]))
    seeds = np.array([net.forward(std(X))[0][0] for net, std in w["nets"]])
    th_net = seeds.mean(0)
    in_support = bool(np.isfinite(po.log_prior(w["cfg"], th_net[None, :])[0]))
    return dict(lab=p["lab"], fluid=p["material_id"].replace("GB_", ""), profile_id=p["profile_id"], model=model,
                inputs=inputs, ess=r["ess"],
                err_posterior_mean=err(r["mean"], p), err_posterior_mode=err(r["mode"], p),
                err_network_mean_of_copies=float(np.mean([err(s, p) for s in seeds])), err_network_averaged=err(th_net, p),
                dist_network_to_posterior_mean=curve_distance(th_net, r["mean"], p),
                dist_copies_to_posterior_mean=float(np.mean([curve_distance(s, r["mean"], p) for s in seeds])),
                misfit_posterior_mean=float(relative_misfit(X8, v, r["mean"], model)[0]),
                misfit_network=float(relative_misfit(X8, v, th_net, model)[0]),
                network_estimate_in_prior_support=in_support,
                **{f"pm_{k}": x for k, x in zip(("beta", "n", "kappa", "phi"), r["mean"])},
                **{f"sd_{k}": x for k, x in zip(("beta", "n", "kappa", "phi"), r["sd"])},
                **{f"net_{k}": x for k, x in zip(("beta", "n", "kappa", "phi"), th_net)})


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    real = real_inputs()
    jobs = [(p, model, "as measured") for p in real for model in MODELS]
    jobs += [(p, "noslip", "wall velocity subtracted") for p in real if p["lab"] == "lab 1"]
    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        rows = list(ex.map(_one, jobs, chunksize=2))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_profile.csv", index=False)
    cols = ["err_posterior_mean", "err_posterior_mode", "err_network_mean_of_copies", "err_network_averaged",
            "dist_network_to_posterior_mean", "dist_copies_to_posterior_mean", "misfit_posterior_mean", "misfit_network"]
    by = d.groupby(["model", "inputs", "fluid"], sort=False)[cols].median()
    by["profiles"] = d.groupby(["model", "inputs", "fluid"], sort=False).size()
    by["min_ess"] = d.groupby(["model", "inputs", "fluid"], sort=False).ess.min()
    by.to_csv(OUT / "by_fluid.csv")
    pd.set_option("display.width", 250)
    print(by.round(3).to_string())


if __name__ == "__main__":
    main()
