"""Measured profiles at the resolution the digitized data have (post hoc; answers "you threw data away").

python -m src.measured_dense [--workers 2] [--retrain]

Everywhere else a measured profile is reduced to m = 8 equally spaced points (axis to wall) by linear interpolation
before any estimator sees it. Here the comparison on the 35 measured profiles is repeated with more points.

Inputs
  m24      24 equally spaced points, same interpolator as the m = 8 analysis (src.expert_checks.measured); all profiles
  m48      48 equally spaced points, same interpolator; data set A only (its profiles have 48 to 76 digitized points)
  native   the digitized points themselves, no interpolation and no extrapolated wall value. Where a profile was
           measured on both sides of the axis the two sides are folded onto one radius (x = |r| / R). These are exactly
           the points the interpolator is built from (see native_points). Fits only: a network needs a fixed layout.

Estimators
  LS and MAP fits (Gaussian prior = mean and standard deviation of the networks' training parameters, assumed noise 1 %
  of the largest velocity), each with the slip model and with the no-slip model, on every input.
  Networks trained for the layout (configs/conf_dense_*.yaml, 1 % noise, physics weight 1, seeds 0, 1, 2, averaged in
  theta); these are the networks of the dense simulated grid (src.run_grid), retrained here and stored under
  checkpoints/measured_dense/.
  Exact posterior mean (src.posterior) under the slip and under the no-slip training model, on m24 (and m48 for data
  set A), and the distance between the network's flow curve and the posterior-mean flow curve
  (src.bayes_measured.curve_distance).
  For data set A the no-slip estimators are also given the profile with its wall value subtracted, as at m = 8.

Three of the four profiles of data set B lie outside the velocity range of the training prior (centreline velocity / R
up to 500 1/s against a prior limit of 133 1/s). As in src.bayes_measured their posteriors are computed anyway and can
be recognised by the misfit of the posterior-mean profile (40 % and more) and by the column
outside_prior_velocity_range; they are not a reference for anything.

Scores are those of src.measured_summary. The m = 8 values in by_fluid.csv are carried from
results/measured/per_profile.csv (and, for the no-slip posterior, results/bayes_measured/per_profile.csv); nothing in
those files is recomputed or changed.

Baseline for the distance between network and exact posterior mean: the same distance on the first N_BASE simulated
test profiles of each dense layout (where the model is exact), next to the stored m = 8 values for the same test
conditions (results/bayes_reference/agreement_per_case.csv). Without it a larger distance on measured profiles could
not be told apart from a network that has simply learned the denser problem less well.

Outputs: results/measured_dense/per_profile.csv, by_fluid.csv, networks.csv, synthetic_agreement.csv,
synthetic_agreement_per_case.csv, README.txt
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src import posterior as po  # noqa: E402
from src.bayes_measured import curve_distance  # noqa: E402
from src.config import ROOT, derive_rng, load_config  # noqa: E402
from src.consistency_check import relative_misfit  # noqa: E402
from src.data import load_observations  # noqa: E402
from src.eval_map import prior_from_config  # noqa: E402
from src.expert_checks import EXP, SETS, measured  # noqa: E402
from src.fit_nls import box_arrays, fit_profile  # noqa: E402
from src.generalization import flow_err  # noqa: E402
from src.ingest_garciablanco import half  # noqa: E402
from src.ingest_peixinho import dense_half_profile  # noqa: E402
from src.measured_summary import BOX, FLUIDS, _scores  # noqa: E402
from src.mlp import features  # noqa: E402
from src.models import get_spec  # noqa: E402
from src.probe_slip import load_checkpoint  # noqa: E402
from src.train_synthetic import save_checkpoint, train_one  # noqa: E402

OUT = ROOT / "results" / "measured_dense"
CK = ROOT / "checkpoints" / "measured_dense"
SEED = 20261122
NOISE, LAM, SEEDS = 0.01, 1.0, (0, 1, 2)
MODELS = ("noslip", "slip")
LAYOUTS = {24: ("A", "B", "C"), 48: ("A",)}       # equally spaced layouts and the data sets they are applied to
N_BASE = 100                                      # simulated test profiles per model and layout for the baseline
LABEL = {"noslip": "no-slip", "slip": "slip"}
SUB = ", wall velocity subtracted"
_W = {}


def layout(m):
    return np.arange(m) / (m - 1)


def native_points(set_, d):
    """The digitized points of one profile as the interpolator of its data set uses them: (x = |r|/R, u), sorted by x.

    A  src.experimental_ingest.sample_at interpolates all bins of the one measured radius (np.interp, so a layout point
       beyond the outermost bin gets the outermost value).
    B  src.ingest_peixinho.sample_with_wall interpolates dense_half_profile, i.e. all points of both sides merged on |x|;
       beyond the outermost point it extrapolates a line through the outermost four points.
    C  src.ingest_garciablanco.sample_sym interpolates each side separately (same linear extrapolation beyond the
       outermost point of that side) and averages the two; folded, the points of both sides form one set.
    """
    if set_ == "A":
        q = d.sort_values("x")
        return q.x.values, q.u_m_per_s.values
    if set_ == "B":
        return dense_half_profile(d)
    xs, us = zip(*(half(d, side) for side in (-1, 1)))
    x, u = np.concatenate(xs), np.concatenate(us)
    assert len(x) == len(d), "points without a side"
    o = np.argsort(x, kind="stable")
    return x[o], u[o]


def profiles():
    """measured() plus the native points of each profile and the number of layout points beyond the outermost one."""
    raw = {}
    for _, stem, _ in SETS:
        d = pd.read_csv(EXP / f"{stem}_profiles.csv")
        raw.update({pid: g for pid, g in d.groupby("profile_id")})
    prof = measured()
    cfg = load_config("configs/conf_slip.yaml")   # velocity range of the training prior, the same for both models
    v_lo, v_hi = np.array(cfg["fluid"]["u_center_range"]) / cfg["geometry"]["R"]
    for p in prof:
        d = raw[p["profile_id"]]
        p["fluid"] = p["material_id"].replace("GB_", "")
        p["x_nat"], p["u_nat"] = native_points(p["set"], d)
        # outermost radius with data on every side the interpolator uses
        p["x_outer"] = float(d.groupby("side").x.max().min()) if p["set"] == "C" else float(d.x.max())
        if p["set"] in ("A", "B"):   # the interpolator passes through the native points
            assert np.allclose(p["u"](p["x_nat"]), p["u_nat"], rtol=0, atol=1e-12), p["profile_id"]
        p["ref"] = dict(tau_y=p["ty"], K=p["K"], n=p["n"], tau_w=p["tau_w"])    # keys of bayes_measured.curve_distance
        vc = float(p["u"](np.array([0.0]))[0]) / p["R"]                         # centreline velocity / R [1/s]
        p["outside"] = bool(vc < v_lo or vc > v_hi)
    return prof


def inputs_of(p):
    """(name, x, u [m/s], number of points beyond the outermost digitized radius) for every input of a profile."""
    out = []
    for m, sets in LAYOUTS.items():
        if p["set"] in sets:
            x = layout(m)
            out.append((f"m{m}", x, p["u"](x), int(np.sum(x > p["x_outer"] + 1e-12))))
    out.append(("native", p["x_nat"], p["u_nat"], 0))
    return out


def _init():
    _W["prof"] = profiles()


# ------------------------------------------------------------------------------------------------------- networks
def ck_path(model, m, seed):
    return CK / f"mlp_dense_{model}_m{m}_noise{NOISE:g}_lam{LAM:g}_seed{seed}.npz"


def _train(job):
    """Train (or reload) one network for a dense layout; returns its record and its estimates on the test profiles."""
    model, m, seed, retrain = job
    cfg = load_config(f"configs/conf_dense_{model}.yaml")
    path = ck_path(model, m, seed)
    want = dict(config=cfg["name"], config_hash=cfg["_hash"], model=model, m=m, noise=NOISE, lam=LAM, seed=seed)
    meta = None
    if path.exists() and not retrain:
        net, std, meta = load_checkpoint(path)
        if any(meta.get(k) != v for k, v in want.items()):
            meta = None
    if meta is None:
        net, std, th_sd, meta, _ = train_one(cfg, LAM, seed, m, NOISE)
        meta = dict(meta, **want)
        CK.mkdir(parents=True, exist_ok=True)
        save_checkpoint(path, net, std, th_sd, meta)
    te = load_observations(cfg, "test", m, NOISE)
    X, _, _ = features(te.x, te.u_noisy, te.conds.R.values)
    return dict(meta, checkpoint=str(path.relative_to(ROOT))), net.forward(std(X))[0]


def train_networks(ex, retrain):
    """All networks, their training record, and a check against the dense simulated grid (results/conf_dense_*)."""
    jobs = [(model, m, s, retrain) for m in sorted(LAYOUTS, reverse=True) for model in MODELS for s in SEEDS]
    res = list(ex.map(_train, jobs))
    rows, nets, test_theta = [], {}, {}
    for model in MODELS:
        cfg = load_config(f"configs/conf_dense_{model}.yaml")
        grid = pd.read_csv(ROOT / "results" / cfg["name"] / "grid_summary.csv")
        for m in LAYOUTS:
            got = [(meta, th) for (mo, mm, _, _), (meta, th) in zip(jobs, res) if (mo, mm) == (model, m)]
            te = load_observations(cfg, "test", m, NOISE)
            test_theta[(model, m)] = np.mean([th for _, th in got], axis=0)
            med = float(np.median(flow_err(test_theta[(model, m)], te.conds)))
            g = grid[(grid.method == "MLP + physics loss") & (grid.m == m) & np.isclose(grid.noise, NOISE)]
            for meta, th in got:
                rows.append(dict(meta, test_err_median_this_copy=float(np.median(flow_err(th, te.conds))),
                                 test_err_median_three_averaged=med,
                                 test_err_median_dense_grid=float(g.err_flowcurve_logrms_median.iloc[0])))
            nets[(model, m)] = [load_checkpoint(ck_path(model, m, s))[:2] for s in SEEDS]
    return nets, pd.DataFrame(rows), test_theta


def net_copies(nets, x, u, R):
    X, _, _ = features(x, u[None, :], np.array([R]))
    return np.array([net.forward(std(X))[0][0] for net, std in nets])


# ------------------------------------------------------------------------------------------------------- fits
def _fit(i):
    """LS and MAP with either model on every input of profile i (and, data set A, no-slip on the wall-subtracted input)."""
    p = _W["prof"][i]
    priors = _W.setdefault("priors", {m: prior_from_config(load_config(f"configs/conf_{m}.yaml")) for m in MODELS})
    out = []
    for name, x, u, _ in inputs_of(p):
        cases = [(model, False) for model in MODELS] + ([("noslip", True)] if p["set"] == "A" else [])
        for model, sub in cases:
            uu = u - float(p["u"](np.array([1.0]))[0]) if sub else u
            lo, hi = box_arrays(BOX, model)
            for meth, prior in (("LS", None), ("MAP", priors[model])):
                r = fit_profile(x, uu, p["R"], lo, hi, 3, 2000,
                                derive_rng(SEED, "measured_dense_fit", p["profile_id"], name, model, meth, sub), model,
                                prior=prior)
                span = hi - lo
                on_bound = bool(np.any((r["theta"] - lo < 2e-3 * span) | (hi - r["theta"] < 2e-3 * span)))
                out.append(dict(profile_id=p["profile_id"], input=name, model=model, sub=sub, meth=meth,
                                theta=r["theta"], on_bound=on_bound))
    return out


# ------------------------------------------------------------------------------------------------------- posterior
def _pool(model, m):
    """Prior draws of the training generator (the pool of src.bayes_measured) and their velocities at layout m."""
    if model not in _W:
        cfg = load_config(f"configs/conf_{model}.yaml")
        _W[model] = dict(cfg=cfg, pool_v={},
                         pool=po.prior_pool(cfg, po.N_POOL, derive_rng(cfg["seed"], "posterior_pool", f"conf_{model}")))
    w = _W[model]
    if m not in w["pool_v"]:
        w["pool_v"] = {m: np.vstack([get_spec(model)["fn"](layout(m), w["pool"][k:k + 20000])[0]
                                     for k in range(0, len(w["pool"]), 20000)])}   # one layout in memory at a time
    return w["cfg"], w["pool"], w["pool_v"][m]


def _posterior(job):
    i, model, m, sub = job
    p = _W["prof"][i]
    cfg, pool, pool_v = _pool(model, m)
    x = layout(m)
    u = p["u"](x)
    v = (u - u[-1] if sub else u) / p["R"]
    rng = derive_rng(cfg["seed"], "measured_dense_posterior", model, m, sub, p["profile_id"])
    r = po.sample_posterior(cfg, x, v, NOISE, rng, pool, pool_v)
    return dict(profile_id=p["profile_id"], input=f"m{m}", model=model, sub=sub, theta=r["mean"], sd=r["sd"],
                ess=r["ess"], n_drawn=r["n_drawn"])


def _baseline(job):
    """Exact posterior mean for simulated test profile k of a dense layout."""
    model, m, k = job
    cfg, pool, pool_v = _pool(model, m)
    if ("test", model, m) not in _W:
        _W[("test", model, m)] = load_observations(load_config(f"configs/conf_dense_{model}.yaml"), "test", m, NOISE)
    te = _W[("test", model, m)]
    c = te.conds.iloc[k]
    rng = derive_rng(cfg["seed"], "measured_dense_baseline", model, m, c.condition_id)
    r = po.sample_posterior(cfg, te.x, te.u_noisy[k] / c.R, NOISE, rng, pool, pool_v)
    return dict(model=model, m=m, k=k, theta=r["mean"], ess=r["ess"])


def baseline_tables(base, test_theta):
    """Per-case and summary tables of the network-to-posterior-mean distance on simulated test profiles."""
    m8 = pd.read_csv(ROOT / "results" / "bayes_reference" / "agreement_per_case.csv")
    m8 = m8[m8.estimator == "Network"].set_index("condition_id").dist_flowcurve_to_postmean
    rows = []
    for (model, m), th_net in test_theta.items():
        c = load_observations(load_config(f"configs/conf_dense_{model}.yaml"), "test", m, NOISE).conds
        for r in (q for q in base if (q["model"], q["m"]) == (model, m)):
            t = c.iloc[r["k"]]
            ref = dict(tau_y=t.tau_y, K=t.K, n=t.n, tau_w=t.tau_w)
            rows.append(dict(model=model, m=m, condition_id=t.condition_id, ess=r["ess"],
                             dist_network=curve_distance(th_net[r["k"]], r["theta"], ref),
                             err_network=float(flow_err(th_net[r["k"]][None, :], c.iloc[[r["k"]]])[0]),
                             err_posterior_mean=float(flow_err(r["theta"][None, :], c.iloc[[r["k"]]])[0]),
                             dist_network_m8=m8[t.condition_id.replace("conf_dense_", "conf_")]))
    pc = pd.DataFrame(rows)
    g = pc.groupby(["model", "m"], sort=False)
    summ = pd.DataFrame(dict(profiles=g.size(), dist_network_median=g.dist_network.median(),
                             dist_network_p90=g.dist_network.quantile(0.9),
                             dist_network_m8_median=g.dist_network_m8.median(),
                             dist_network_m8_p90=g.dist_network_m8.quantile(0.9),
                             err_network_median=g.err_network.median(),
                             err_posterior_mean_median=g.err_posterior_mean.median(), min_ess=g.ess.min())).reset_index()
    return pc, summ


# ------------------------------------------------------------------------------------------------------- tables
def _m8_rows(prof):
    """The m = 8 values of the same estimators, from the stored tables (read only)."""
    keep = [f"{a}, {LABEL[m]} model" for a in ("LS", "MAP") for m in MODELS]
    keep += [k + SUB for k in keep if "no-slip" in k]
    keep += ["No-slip network", "Slip network", "No-slip network" + SUB, "Exact posterior mean, slip model"]
    src = "results/measured/per_profile.csv"
    a = pd.read_csv(ROOT / src)
    a = a[a.method.isin(keep)].copy()
    a["source"] = src
    # the no-slip posterior at m = 8 is only in the table of src.bayes_measured
    src = "results/bayes_measured/per_profile.csv"
    b = pd.read_csv(ROOT / src)
    b = b[b.model == "noslip"]
    by_id = {p["profile_id"]: p for p in prof}
    rows = []
    for _, q in b.iterrows():
        p = by_id[q.profile_id]
        rows.append(dict(set=p["set"], fluid=p["fluid"], profile_id=q.profile_id, tau_w=p["tau_w"], tau_y_ref=p["ty"],
                         n_ref=p["n"], method="Exact posterior mean, no-slip model" + (SUB if "subtracted" in q.inputs else ""),
                         tau_y_hat=q.pm_beta * p["tau_w"], K_hat=np.exp(q.pm_kappa) * p["tau_w"], n_hat=q.pm_n, phi_hat=0.0,
                         err=q.err_posterior_mean, misfit=q.misfit_posterior_mean, ess=q.ess,
                         dist_network=q.dist_network_to_posterior_mean, source=src))
    d = pd.concat([a, pd.DataFrame(rows)], ignore_index=True)
    d["input"], d["n_points"], d["n_beyond_outermost"] = "m8", 8, np.nan
    d["outside_prior_velocity_range"] = d.profile_id.map({p["profile_id"]: p["outside"] for p in prof})
    return d


def _by_fluid(d):
    def agg(g):
        def med(c):
            return g[c].median() if c in g and g[c].notna().any() else np.nan
        return pd.Series(dict(profiles=len(g), n_points_min=g.n_points.min(), n_points_max=g.n_points.max(),
                              err=g.err.median(), err_copies_mean=med("err_copies_mean"),
                              tau_y_ratio=(g.tau_y_hat / g.tau_y_ref).median(), n_hat=g.n_hat.median(),
                              n_ref=g.n_ref.iloc[0], phi_hat=g.phi_hat.median(), misfit=g.misfit.median(),
                              bias=med("bias"), on_bound=g.on_bound.astype(float).mean() if g.on_bound.notna().any() else np.nan,
                              dist_network=med("dist_network"), min_ess=g.ess.min() if g.ess.notna().any() else np.nan,
                              outside_prior_velocity_range=g.outside_prior_velocity_range.astype(float).mean(),
                              source=g.source.iloc[0]))
    by = d.groupby(["method", "fluid", "input"], sort=False).apply(agg, include_groups=False).reset_index()
    by["fluid"] = pd.Categorical(by.fluid, FLUIDS)
    by["input"] = pd.Categorical(by["input"], ["m8", "m24", "m48", "native"])
    return by.sort_values(["method", "fluid", "input"], kind="stable").reset_index(drop=True)


README = """Measured profiles at the resolution of the digitized data. Written by python -m src.measured_dense.

Inputs (column "input")
  m8      eight equally spaced points; values copied from results/measured/per_profile.csv and, for the no-slip
          posterior, results/bayes_measured/per_profile.csv (by_fluid.csv only, see its column "source")
  m24     24 equally spaced points from the axis to the wall, linear interpolation with the interpolator of the m = 8
          analysis (src.expert_checks.measured); all 35 profiles
  m48     48 equally spaced points, same interpolator; data set A only
  native  the digitized points, no interpolation; fits only. A: the bins of the one measured radius. B and C: the points
          of both sides of the axis folded onto one radius, x = |r| / R (P2 was digitized on one side only). No value is
          added at the wall: where the digitized points stop short of the wall the fit has no point there. In data set
          A a point is a 0.1 mm bin of the curve traced from the published figure, not one velocity reading, so
          neighbouring points are not independent and their number is that of the trace, not of the measurement. The
          equally spaced layouts do contain a wall point, which the interpolator extrapolates for data sets B and C
          (a line through the outermost four points, clipped at zero) and holds at the outermost bin for the three
          profiles of data set A that stop short of the wall. n_beyond_outermost counts the layout points that lie
          beyond the outermost digitized radius.

Methods (column "method"; names as in results/measured/per_profile.csv)
  LS, <model> model            least squares, 3 starts, box of the other analyses
  MAP, <model> model           the same with the Gaussian prior of the training set and an assumed noise of 1 % of the
                               largest velocity (every point counts as one independent reading)
  Slip network, No-slip network   networks trained for the layout (configs/conf_dense_*.yaml, 1 % noise, physics
                               weight 1, seeds 0, 1, 2), the three copies averaged in theta; see networks.csv
  Exact posterior mean, <model> model   src.posterior under the training prior and noise model of that model
  ..., wall velocity subtracted   data set A, no-slip estimators: the value at the wall (interpolator at x = 1) is
                               subtracted from every point first

per_profile.csv, one row per profile, input and method
  set, fluid, profile_id, tau_w, tau_y_ref, n_ref   the profile and its rheometer reference
  input, n_points, x_min, x_max   the input and its points (x = r / R)
  n_beyond_outermost           layout points beyond the outermost digitized radius (0 for native)
  method, model                the estimator and its flow model
  tau_y_hat, K_hat, n_hat, phi_hat   the estimate (phi = slip velocity / no-slip centreline velocity)
  tau_y_ratio                  tau_y_hat / tau_y_ref
  err                          flow-curve error against the rheometer law (RMS log stress difference over the two
                               decades of shear rate below the wall shear rate)
  bias                         mean signed log stress difference over the same range
  misfit                       RMS difference between the profile implied by the estimate and the input points,
                               relative to the largest input velocity
  on_bound                     fits: the estimate lies on the box
  err_copies_mean, n_copies_min, n_copies_max   networks: mean error and range of n of the three copies
  sd_beta, sd_n, sd_kappa, sd_phi, ess   posterior: standard deviations and effective sample size
  dist_network, dist_copies    posterior rows: RMS log difference between the flow curve of the network of the same
                               model and input and the posterior-mean flow curve (src.bayes_measured.curve_distance);
                               dist_copies is the mean over the three copies
  misfit_network               posterior rows: misfit of that network's implied profile
  network_in_prior_support     posterior rows: the network's estimate has non-zero prior density
  outside_prior_velocity_range the centreline velocity / R of the profile lies outside the range of the training
                               prior (P1 and two of the three P2 profiles). Their posteriors sit on the edge of the
                               prior (misfit 0.4 and more) and are not a reference; in by_fluid.csv the column is the
                               share of such profiles.

by_fluid.csv, one row per method, fluid and input: medians over the profiles of the fluid of err, err_copies_mean,
  tau_y_ratio, n_hat, phi_hat, misfit, bias, dist_network; on_bound is the share of profiles on the box, min_ess the
  smallest effective sample size, n_points_min and n_points_max the range of the number of points, and source says
  where the row comes from.

networks.csv, one row per trained network: training record, checkpoint file, and the median flow-curve error on the
  simulated test profiles of its layout (this copy; the three copies averaged; the value stored by src.run_grid in
  results/conf_dense_*/grid_summary.csv, which the average must reproduce).

synthetic_agreement.csv, one row per model and layout: the distance between the network's flow curve and the exact
  posterior-mean flow curve on the first N_BASE simulated test profiles of that layout (median and 90th percentile), the
  stored m = 8 values for the same test conditions (results/bayes_reference/agreement_per_case.csv), and the median
  flow-curve errors of the network and of the posterior mean against the true law. This is the baseline for
  dist_network on measured profiles. synthetic_agreement_per_case.csv holds the individual profiles.

Number of native points per profile (x_outer = outermost radius with data on every side the interpolator uses;
m24_beyond and m48_beyond = layout points beyond it)
"""


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--retrain", action="store_true", help="train the networks again even if their checkpoints exist")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    for model in MODELS:   # the dense configurations share prior, pipe and noise model with the paper's
        c8, cd = load_config(f"configs/conf_{model}.yaml"), load_config(f"configs/conf_dense_{model}.yaml")
        assert all(c8[k] == cd[k] for k in ("prior", "fluid", "geometry", "seed", "theta_box", "mlp")), model
    prof = profiles()
    by_id = {p["profile_id"]: i for i, p in enumerate(prof)}
    cfgs = {m: load_config(f"configs/conf_{m}.yaml") for m in MODELS}
    rows = []

    def add(p, name, x, u, n_beyond, method, model, th, **extra):
        s = _scores(p, th, None, u)
        s["misfit"] = float(relative_misfit(x, u / p["R"], np.asarray(th)[None, :4 if model == "slip" else 3], model)[0])
        rows.append(dict(set=p["set"], fluid=p["fluid"], profile_id=p["profile_id"], input=name, n_points=len(x),
                         x_min=float(np.min(x)), x_max=float(np.max(x)), n_beyond_outermost=n_beyond, method=method,
                         model=model, tau_w=p["tau_w"], tau_y_ref=p["ty"], n_ref=p["n"], **s,
                         tau_y_ratio=s["tau_y_hat"] / p["ty"], outside_prior_velocity_range=p["outside"], **extra))

    with ProcessPoolExecutor(a.workers, initializer=_init) as ex:
        nets, net_table, test_theta = train_networks(ex, a.retrain)
        net_table.to_csv(OUT / "networks.csv", index=False)
        print(f"networks ready: {time.perf_counter() - t0:.0f} s", flush=True)
        fits = [r for rs in ex.map(_fit, range(len(prof))) for r in rs]
        print(f"fits done: {time.perf_counter() - t0:.0f} s", flush=True)
        jobs = [(i, model, m, sub) for m, sets in LAYOUTS.items() for model in MODELS for sub in (False, True)
                for i, p in enumerate(prof) if p["set"] in sets and (not sub or (model == "noslip" and p["set"] == "A"))]
        post = list(ex.map(_posterior, jobs, chunksize=2))
        print(f"posteriors done: {time.perf_counter() - t0:.0f} s", flush=True)
        base = list(ex.map(_baseline, [(model, m, k) for m in LAYOUTS for model in MODELS for k in range(N_BASE)],
                           chunksize=4))
        print(f"baseline done: {time.perf_counter() - t0:.0f} s", flush=True)
    base_cases, base_summary = baseline_tables(base, test_theta)
    base_cases.to_csv(OUT / "synthetic_agreement_per_case.csv", index=False)
    base_summary.to_csv(OUT / "synthetic_agreement.csv", index=False)

    inputs = {(p["profile_id"], name): (x, u, nb) for p in prof for name, x, u, nb in inputs_of(p)}

    def data(p, name, sub):
        x, u, nb = inputs[(p["profile_id"], name)]
        return x, (u - float(p["u"](np.array([1.0]))[0]) if sub else u), nb

    for r in fits:
        p = prof[by_id[r["profile_id"]]]
        x, u, nb = data(p, r["input"], r["sub"])
        add(p, r["input"], x, u, nb, f"{r['meth']}, {LABEL[r['model']]} model" + (SUB if r["sub"] else ""), r["model"],
            r["theta"], on_bound=r["on_bound"])
    net_theta = {}
    for p in prof:
        for m, sets in LAYOUTS.items():
            if p["set"] not in sets:
                continue
            for model, sub in [(model, False) for model in MODELS] + ([("noslip", True)] if p["set"] == "A" else []):
                x, u, nb = data(p, f"m{m}", sub)
                copies = net_copies(nets[(model, m)], x, u, p["R"])
                net_theta[(p["profile_id"], f"m{m}", model, sub)] = copies
                add(p, f"m{m}", x, u, nb, ("No-slip network" if model == "noslip" else "Slip network") + (SUB if sub else ""),
                    model, copies.mean(0),
                    err_copies_mean=float(np.mean([_scores(p, c, None, u)["err"] for c in copies])),
                    n_copies_min=float(copies[:, 1].min()), n_copies_max=float(copies[:, 1].max()))
    for r in post:
        p = prof[by_id[r["profile_id"]]]
        x, u, nb = data(p, r["input"], r["sub"])
        copies = net_theta[(r["profile_id"], r["input"], r["model"], r["sub"])]
        th_net = copies.mean(0)
        add(p, r["input"], x, u, nb, f"Exact posterior mean, {LABEL[r['model']]} model" + (SUB if r["sub"] else ""),
            r["model"], r["theta"], ess=r["ess"], **{f"sd_{k}": s for k, s in zip(("beta", "n", "kappa", "phi"), r["sd"])},
            dist_network=curve_distance(th_net, r["theta"], p["ref"]),
            dist_copies=float(np.mean([curve_distance(c, r["theta"], p["ref"]) for c in copies])),
            misfit_network=float(relative_misfit(x, u / p["R"], th_net, r["model"])[0]),
            network_in_prior_support=bool(np.isfinite(po.log_prior(cfgs[r["model"]], th_net[None, :])[0])))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "per_profile.csv", index=False)
    by = _by_fluid(pd.concat([_m8_rows(prof), d.assign(source="this run")], ignore_index=True))
    by.to_csv(OUT / "by_fluid.csv", index=False)
    counts = pd.DataFrame([dict(profile_id=p["profile_id"], set=p["set"], native_points=len(p["x_nat"]),
                                x_innermost=round(float(p["x_nat"].min()), 4), x_outermost=round(float(p["x_nat"].max()), 4),
                                x_outer=round(p["x_outer"], 4),
                                **{f"m{m}_beyond": (int(np.sum(layout(m) > p["x_outer"] + 1e-12)) if p["set"] in s else "")
                                   for m, s in LAYOUTS.items()}) for p in prof])
    (OUT / "README.txt").write_text(README.replace("N_BASE", str(N_BASE)) + counts.to_string(index=False) + "\n")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(net_table[["model", "m", "seed", "epochs_run", "val_L_param", "train_time_s", "test_err_median_three_averaged",
                     "test_err_median_dense_grid"]].round(4).to_string(index=False))
    for col, scale in (("err", 100), ("tau_y_ratio", 1), ("n_hat", 1), ("misfit", 100), ("dist_network", 100)):
        print(f"\n{col}" + (" [%]" if scale == 100 else "") + ", median per fluid")
        w = by.pivot(index=["method", "input"], columns="fluid", values=col).reindex(columns=FLUIDS).dropna(how="all")
        print((scale * w).round(1 if scale == 100 else 3).to_string())
    print("\nnetwork to exact posterior mean on simulated test profiles (baseline)")
    print(base_summary.round(4).to_string(index=False))
    print(f"\ntotal: {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
