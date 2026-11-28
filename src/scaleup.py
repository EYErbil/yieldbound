"""Does a far larger network, far more simulations, or a posterior-estimating network change the answer?

python -m src.scaleup regress     # regression networks in PyTorch: the paper's and one with about 300 times its weights
python -m src.scaleup npe         # neural posterior estimation (normalizing flows) with the sbi package
python -m src.scaleup seeds       # twenty initializations of the paper's network
python -m src.scaleup trainsets   # twenty independent training sets of the paper's size
python -m src.scaleup summary     # tables against the exact posterior of src.bayes_reference

The paper's networks are small (two hidden layers of 64 units, 2500 simulations, three initializations) and written in
NumPy; src.capacity varies their size up to 2 x 256 and 10,000 simulations. Three objections remain, and this module
tests them with standard libraries (PyTorch, and sbi of Tejero-Cantero et al. for the flows; needs the environment
with these packages and uses a GPU if there is one).

regress   The same inputs, output box and loss as the paper, in PyTorch. `2 x 64` on the paper's 2500 simulations is a
          re-implementation, to see that the NumPy code is not the limit. `res 6 x 512` is a residual network of six
          hidden layers of 512 units trained on up to a million simulations.
npe       A conditional normalizing flow trained on (theta, profile) pairs, which returns samples of the posterior
          and not one estimate: the flow, optimizer and stopping rule that sbi uses by default (a masked autoregressive
          flow of five transforms) on 2500 and 100,000 simulations, and a larger neural spline flow on a million
          (batches of 200, 1000 and 4000). Scored by its posterior mean, by the coverage of its intervals, and against
          the exact posterior.
seeds     How much does the headline number move with the initialization, for one network and for the average of three?
trainsets And with the 2500 simulations that happen to be drawn? One network on each of twenty fresh training sets.

Simulations beyond the paper's training set are fresh draws from the generator's prior, filters and noise model
(posterior.prior_pool; one noise draw per simulation). Checkpoints are selected on the paper's validation set and all
scores are on the Table 2 test sets (m = 8, 1 % noise, 500 profiles), where the exact posterior mean is the estimate
with the smallest achievable mean squared parameter error.

Outputs: results/scaleup/{regress,npe,seeds,trainsets}_<generator>.npz, per_case.csv, summary.csv, npe_summary.csv,
seeds_summary.csv. `regress` and `npe` skip what is already stored, so an interrupted run can be started again.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

from src import posterior as po
from src.bayes_agreement import flow_curve_distance
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.fit_nls import box_arrays
from src.generalization import flow_err, summarize
from src.metrics import wall_shear_rate
from src.mlp import features
from src.models import get_spec, theta_columns

OUT = ROOT / "results" / "scaleup"
GENERATORS = ("conf_noslip", "conf_slip")
X8 = np.arange(8) / 7
NOISE = 0.01
N_POOL = 1_000_000
SEEDS = (0, 1, 2)
N_SEEDS_STUDY = 20
N_TRAINSETS = 20
N_BOOT = 10_000
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ARCH = {"2 x 64": dict(width=64, layers=2, residual=False), "res 6 x 512": dict(width=512, layers=6, residual=True)}
# (architecture, simulations, physics weight)
REGRESS = [("2 x 64", 2500, 1.0), ("2 x 64", 1_000_000, 1.0), ("res 6 x 512", 2500, 1.0),
           ("res 6 x 512", 100_000, 1.0), ("res 6 x 512", 1_000_000, 1.0), ("res 6 x 512", 1_000_000, 0.0)]
# (label, simulations, flow settings; {} = the defaults of sbi)
NPE_RUNS = [("NPE, sbi defaults", 2500, {}), ("NPE, sbi defaults", 100_000, {}),
            ("NPE, spline flow", 1_000_000, dict(model="zuko_nsf", hidden_features=128, num_transforms=5))]
NPE_BATCH = {2500: 200, 100_000: 1000, 1_000_000: 4000}     # 200 is the default of sbi
# sbi stops when the validation loss has not improved for 20 epochs. On a million simulations the flow is also stopped
# after 60 epochs, which is 13,500 steps, about the number the regression network takes on the same simulations.
NPE_MAX_EPOCHS = {2500: 2 ** 31 - 1, 100_000: 2 ** 31 - 1, 1_000_000: 60}
N_POST = 2000        # posterior samples per profile


# ---- data -----------------------------------------------------------------------------------------------------
def simulate(cfg, n, tag):
    """n fresh simulations from the training generator: theta, network inputs, v = u / R and its observed scale."""
    model = cfg.get("model", "noslip")
    th = po.prior_pool(cfg, n, derive_rng(cfg["seed"], "scaleup_theta", tag))
    rng = derive_rng(cfg["seed"], "scaleup_noise", tag)
    v = np.empty((n, len(X8)))
    for s in range(0, n, 100_000):
        t = th[s:s + 100_000]
        c = get_spec(model)["fn"](X8, t)[0]
        v[s:s + 100_000] = c + NOISE * c[:, :1] * rng.standard_normal(c.shape)     # sigma = 1 % of the centreline
    X, _, a = features(X8, v, np.ones(n))
    return dict(th=th, X=X, v=v, a=a)


def stored(cfg, split):
    obs = load_observations(cfg, split, 8, NOISE)
    X, v, a = features(obs.x, obs.u_noisy, obs.conds.R.values)
    th = obs.conds[theta_columns(cfg.get("model", "noslip"))].values.astype(float)
    return dict(th=th, X=X, v=v, a=a, conds=obs.conds)


def training_set(cfg, n, pool):
    """The paper's own 2500 simulations for n = 2500, the first n of the fresh pool otherwise."""
    if n == 2500:
        return stored(cfg, "train")
    return {k: v[:n] for k, v in pool.items()}


# ---- regression networks --------------------------------------------------------------------------------------
class Net(nn.Module):
    """E independent networks evaluated together: every weight has a leading dimension for the initialization, so
    that the three (or twenty) seeds of one configuration train in one pass. Member e depends on seeds[e] only."""

    def __init__(self, seeds, n_in, lo, hi, width, layers, residual):
        super().__init__()
        self.residual, self.layers = residual, layers
        sizes = [(n_in, width)] + [(width, width)] * (layers - 1) + [(width, len(lo))]
        W, b = [], []
        for fan_in, fan_out in sizes:
            lim = float(np.sqrt(6.0 / (fan_in + fan_out)))               # Glorot uniform, zero bias, as in src.mlp
            W.append(torch.stack([(torch.rand(fan_in, fan_out, generator=torch.Generator().manual_seed(
                1_000_003 * sd + 31 * len(W))) * 2.0 - 1.0) * lim for sd in seeds]))
            b.append(torch.zeros(len(seeds), 1, fan_out))
        self.W, self.b = nn.ParameterList(W), nn.ParameterList(b)
        self.register_buffer("lo", torch.as_tensor(lo, dtype=torch.float32))
        self.register_buffer("hi", torch.as_tensor(hi, dtype=torch.float32))

    def lin(self, i, h):
        return torch.baddbmm(self.b[i], h, self.W[i])

    def forward(self, x):                                                # x: (E, batch, n_in)
        act = nn.functional.silu
        h = act(self.lin(0, x))
        i = 1
        while i < self.layers:
            if self.residual and i + 1 < self.layers:                    # two layers with a skip connection
                h = h + act(self.lin(i + 1, act(self.lin(i, h))))
                i += 2
            else:
                h = act(self.lin(i, h))
                i += 1
        return self.lo + (self.hi - self.lo) * torch.sigmoid(self.lin(self.layers, h))

    def n_weights(self):
        return sum(p[0].numel() for p in self.parameters())


def profile(x, th, slip):
    """v = u / R of the Herschel-Bulkley profile (src.physics.hb_velocity_theta) in double precision."""
    th = th.double()
    beta, n, kappa = th[..., 0:1], th[..., 1:2], th[..., 2:3]
    p = 1.0 + 1.0 / n
    a = (1.0 - beta).clamp_min(1e-12)
    s = x - beta
    on = s > 0
    sp = torch.where(on, torch.where(on, s, torch.ones_like(s)) ** p, torch.zeros_like(s))
    pref = n / (n + 1.0) * torch.exp(-kappa / n)
    v = pref * (a ** p - sp)
    if slip:
        v = v + th[..., 3:4] * pref * a ** p
    return v


def losses(th_hat, th, th_sd, x, v, a, slip, with_phys=True):
    """The paper's two losses for every member: (E,) each."""
    lp = (((th_hat.double() - th) / th_sd) ** 2).mean(dim=(1, 2))
    lph = (((profile(x, th_hat, slip) - v) / a[..., None]) ** 2).mean(dim=(1, 2)) if with_phys else torch.zeros_like(lp)
    return lp, lph


def train_regress(cfg, arch, tr, va, lam, seeds):
    """Train one network per seed, together; returns the networks, their input scaling and a record per seed.

    Up to 10,000 simulations the protocol is the paper's (batches of 64, constant learning rate, validation every
    epoch, patience of 200 epochs, at most 3000 epochs). Above, batches of 4096 and a cosine learning-rate schedule
    over a fixed number of steps (about 300 passes over 100,000 simulations, 60 over a million), with the best
    validation checkpoint kept."""
    model = cfg.get("model", "noslip")
    slip = model == "slip"
    lo, hi = box_arrays(cfg["theta_box"], model)
    E = len(seeds)
    gens = [torch.Generator().manual_seed(7919 * sd + 1) for sd in seeds]
    f32 = lambda z: torch.as_tensor(z, dtype=torch.float32, device=DEV)      # noqa: E731
    f64 = lambda z: torch.as_tensor(z, dtype=torch.float64, device=DEV)      # noqa: E731
    mu, sd = tr["X"].mean(0), tr["X"].std(0) + 1e-8
    Xtr, Xva = f32((tr["X"] - mu) / sd), f32((va["X"] - mu) / sd).expand(E, -1, -1)
    th_sd = f64(tr["th"].std(0))
    Ttr, Vtr, Atr = f64(tr["th"]), f64(tr["v"]), f64(tr["a"])
    Tva = f64(va["th"]).expand(E, -1, -1)
    x = f64(X8)
    net = Net(seeds, Xtr.shape[1], lo, hi, **ARCH[arch]).to(DEV)
    big, n = ARCH[arch]["residual"], len(Xtr)
    small_data = n <= 10_000
    opt = torch.optim.Adam(net.parameters(), lr=3e-4 if big else 1e-3)
    if small_data:
        B = 64
        every = int(np.ceil(n / B))
        steps, patience, sched = 3000 * every, 200, None
    else:
        B = 4096
        steps = 8000 if n <= 100_000 else 15_000
        every, patience = 250, 10 ** 9
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-5)
    best = torch.full((E,), float("inf"), device=DEV, dtype=torch.float64)
    best_state = [p.detach().clone() for p in net.parameters()]
    best_step = torch.zeros(E, dtype=torch.long, device=DEV)
    wait = torch.zeros(E, dtype=torch.long, device=DEV)
    done = torch.zeros(E, dtype=torch.bool, device=DEV)
    stop_step = torch.full((E,), steps, dtype=torch.long, device=DEV)
    t0 = time.perf_counter()
    k = n
    for step in range(1, steps + 1):
        if k >= n:
            perm, k = torch.stack([torch.randperm(n, generator=g) for g in gens]).to(DEV), 0
        idx = perm[:, k:k + B]
        k += B
        lp, lph = losses(net(Xtr[idx]), Ttr[idx], th_sd, x, Vtr[idx], Atr[idx], slip, lam > 0)
        opt.zero_grad(set_to_none=True)
        (lp + lam * lph).sum().backward()
        opt.step()
        if sched is not None:
            sched.step()
        if step % every == 0 or step == steps:
            with torch.no_grad():
                vl = (((net(Xva).double() - Tva) / th_sd) ** 2).mean(dim=(1, 2))
                if not torch.isfinite(vl).all():
                    raise FloatingPointError(f"validation loss is not finite ({arch}, N = {n})")
                better = (vl < best - 1e-7) & ~done
                for bs, p in zip(best_state, net.parameters()):
                    bs[better] = p.detach()[better]
                best = torch.where(better, vl, best)
                best_step = torch.where(better, torch.full_like(best_step, step), best_step)
                wait = torch.where(better, torch.zeros_like(wait), wait + 1)
                newly = (wait >= patience) & ~done
                stop_step = torch.where(newly, torch.full_like(stop_step, step), stop_step)
                done |= newly
            if bool(done.all()):
                break
    with torch.no_grad():
        for bs, p in zip(best_state, net.parameters()):
            p.copy_(bs)
    dt = time.perf_counter() - t0
    recs = [dict(arch=arch, N=n, lam=lam, seed=int(sd_), steps=int(stop_step[e]), best_step=int(best_step[e]),
                 val_L_param=float(best[e]), n_params=net.n_weights(), train_time_s=dt / E)
            for e, sd_ in enumerate(seeds)]
    return net, (mu, sd), recs


def predict(net, scale, X):
    """theta for every member: (E, profiles, d)."""
    mu, sd = scale
    with torch.no_grad():
        Xs = torch.as_tensor((X - mu) / sd, dtype=torch.float32, device=DEV)
        return net(Xs.expand(net.W[0].shape[0], -1, -1)).double().cpu().numpy()


def regress(only=None):
    OUT.mkdir(parents=True, exist_ok=True)
    for name in GENERATORS:
        cfg = load_config(f"configs/{name}.yaml")
        va, te = stored(cfg, "val"), stored(cfg, "test")
        pool = simulate(cfg, N_POOL, "pool")
        f = OUT / f"regress_{name}.npz"
        res = dict(np.load(f, allow_pickle=True)) if f.exists() else {}
        recs = list(res.pop("records", []))
        for arch, n, lam in REGRESS:
            key = f"{arch}|{n}|{lam:g}"
            if key in res or (only and arch not in only):
                continue
            net, scale, rec = train_regress(cfg, arch, training_set(cfg, n, pool), va, lam, SEEDS)
            res[key] = predict(net, scale, te["X"])
            if DEV.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                predict(net, scale, te["X"])
            if DEV.type == "cuda":
                torch.cuda.synchronize()
            t_inf = 1e3 * (time.perf_counter() - t0) / 20 / len(te["X"]) / len(SEEDS)
            for r in rec:
                r.update(generator=name, key=key, infer_ms_per_profile=t_inf)
                print({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
            recs += rec
            np.savez(f, records=np.array(recs, dtype=object), **res)


# ---- neural posterior estimation ------------------------------------------------------------------------------
def npe():
    from sbi.inference import NPE
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform
    OUT.mkdir(parents=True, exist_ok=True)
    for name in GENERATORS:
        cfg = load_config(f"configs/{name}.yaml")
        model = cfg.get("model", "noslip")
        names = theta_columns(model)
        te = stored(cfg, "test")
        pool = simulate(cfg, N_POOL, "pool")
        lo, hi = box_arrays(cfg["theta_box"], model)
        for j, k in enumerate(names):                 # the generator's support where it is a box; kappa: the fit's box
            if k in cfg["prior"]:
                lo[j], hi[j] = cfg["prior"][k]["low"], cfg["prior"][k]["high"]
        prior = BoxUniform(low=torch.as_tensor(lo, dtype=torch.float32, device=DEV),
                           high=torch.as_tensor(hi, dtype=torch.float32, device=DEV))
        f = OUT / f"npe_{name}.npz"
        res = dict(np.load(f, allow_pickle=True)) if f.exists() else {}
        recs = list(res.pop("records", []))
        Xte = torch.as_tensor(te["X"], dtype=torch.float32, device=DEV)
        for label, n, kw in NPE_RUNS:
            key = f"{label}|{n}"
            if key + "|mean" in res:
                continue
            tr = training_set(cfg, n, pool)
            part = OUT / f"npe_{name}_part.npz"       # the flows of this configuration that are already trained
            got = dict(np.load(part, allow_pickle=True)) if part.exists() else {}
            if str(got.get("key")) != key:
                got = {"key": key, "records": np.array([], dtype=object)}
            samples = [got[f"s{seed}"] for seed in SEEDS if f"s{seed}" in got]
            recs_key = list(got["records"])
            for seed in SEEDS[len(samples):]:
                torch.manual_seed(seed)
                t0 = time.perf_counter()
                inf = NPE(prior=prior, density_estimator=posterior_nn(**{"model": "maf", **kw}), device=str(DEV),
                          show_progress_bars=False)
                inf.append_simulations(torch.as_tensor(tr["th"], dtype=torch.float32),
                                       torch.as_tensor(tr["X"], dtype=torch.float32))
                est = inf.train(training_batch_size=NPE_BATCH[n], max_num_epochs=NPE_MAX_EPOCHS[n],
                                show_train_summary=False)
                t_train = time.perf_counter() - t0
                post = inf.build_posterior(est)
                t0 = time.perf_counter()
                s = post.sample_batched((N_POST,), x=Xte, show_progress_bars=False).float().cpu().numpy()
                t_s = time.perf_counter() - t0
                samples.append(s)                     # (N_POST, profiles, d)
                rec = dict(generator=name, key=key, label=label, N=n, seed=seed, train_time_s=t_train,
                           epochs=int(inf.summary["epochs_trained"][-1]),
                           n_params=sum(p.numel() for p in est.parameters()),
                           sample_ms_per_profile=1e3 * t_s / len(te["X"]))
                recs_key.append(rec)
                print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items()}, flush=True)
                got[f"s{seed}"] = s
                np.savez(part, **{**got, "records": np.array(recs_key, dtype=object)})
                del inf, est, post
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()
            recs += recs_key
            s = np.concatenate(samples, axis=0).astype(float)   # the three flows as one equal-weight mixture
            c = te["conds"]
            gw = wall_shear_rate(c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)
            gd = gw[None, :, None] * 10.0 ** np.linspace(-2.0, 0.0, 50)[None, None, :]
            tw = c.tau_w.values[None, :, None]
            lt = np.zeros(gd.shape[1:])               # mean log stress curve; all samples at once need several GB
            for q in np.array_split(s, max(1, len(s) // 250)):
                lt += np.log(q[:, :, 0:1] * tw + np.exp(q[:, :, 2:3]) * tw * gd ** q[:, :, 1:2]).sum(0)
            lt /= len(s)
            ref = np.log(c.tau_y.values[:, None] + c.K.values[:, None] * gd[0] ** c.n.values[:, None])
            res[key + "|mean"] = s.mean(0)
            res[key + "|sd"] = s.std(0)
            res[key + "|q"] = np.quantile(s, [0.05, 0.25, 0.75, 0.95], axis=0)
            res[key + "|seed_means"] = np.array([q.mean(0) for q in samples])
            res[key + "|err_mean_curve"] = np.sqrt(np.mean((lt - ref) ** 2, axis=1))
            np.savez(f, records=np.array(recs, dtype=object), **res)
            part.unlink(missing_ok=True)


# ---- initializations ------------------------------------------------------------------------------------------
def seeds():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in GENERATORS:
        if (OUT / f"seeds_{name}.npz").exists():
            continue
        cfg = load_config(f"configs/{name}.yaml")
        tr, va, te = stored(cfg, "train"), stored(cfg, "val"), stored(cfg, "test")
        net, scale, rec = train_regress(cfg, "2 x 64", tr, va, 1.0, tuple(range(N_SEEDS_STUDY)))
        np.savez(OUT / f"seeds_{name}.npz", theta=predict(net, scale, te["X"]),
                 steps=np.array([r["steps"] for r in rec]))
        print(name, "epochs", [r["steps"] // 40 for r in rec], round(rec[0]["train_time_s"] * len(rec)), "s", flush=True)


def trainsets():
    OUT.mkdir(parents=True, exist_ok=True)
    for name in GENERATORS:
        f = OUT / f"trainsets_{name}.npz"
        if f.exists():
            continue
        cfg = load_config(f"configs/{name}.yaml")
        va, te = stored(cfg, "val"), stored(cfg, "test")
        pool = simulate(cfg, 2500 * N_TRAINSETS, "trainsets")
        th = []
        for k in range(N_TRAINSETS):
            tr = {q: v[2500 * k:2500 * (k + 1)] for q, v in pool.items()}
            net, scale, rec = train_regress(cfg, "2 x 64", tr, va, 1.0, (0,))
            th.append(predict(net, scale, te["X"])[0])
            print(name, "training set", k, "epochs", rec[0]["steps"] // 40, round(rec[0]["train_time_s"]), "s", flush=True)
        np.savez(f, theta=np.array(th))


# ---- tables ---------------------------------------------------------------------------------------------------
def _reference(name):
    cfg = load_config(f"configs/{name}.yaml")
    te = stored(cfg, "test")
    c = te["conds"]
    post = pd.read_csv(ROOT / "results" / "bayes_reference" / "posterior_theta.csv")
    p = post[post.generator == name].set_index("condition_id").loc[c.condition_id]
    pm = p[["pm_beta", "pm_n", "pm_kappa"]].values
    psd = p[["sd_beta", "sd_n", "sd_kappa"]].values
    cond = pd.read_csv(ROOT / "data" / "synthetic" / name / "conditions.csv")
    sd_tr = cond[cond.split == "train"][["beta", "n", "kappa"]].values.std(0)
    th_true = np.c_[c.beta.values, c.n.values, c.kappa.values]
    return cfg, te, c, pm, psd, sd_tr, th_true, float(np.mean(((pm - th_true) / sd_tr) ** 2))


def _score(th, c, pm, sd_tr, th_true, mse_pm):
    """Scores of one estimate per test profile. The ratio of its mean squared parameter error to that of the exact
    posterior mean comes with a 95 % interval from a paired bootstrap of the test profiles: on 500 profiles an
    estimator can fall below the minimum, which holds for the expectation, by chance."""
    e = flow_err(th, c)
    s = summarize(e)
    v, ref = np.mean(((th[:, :3] - th_true) / sd_tr) ** 2, axis=1), np.mean(((pm - th_true) / sd_tr) ** 2, axis=1)
    idx = derive_rng(20261122, "scaleup_bootstrap").integers(0, len(v), size=(N_BOOT, len(v)))
    r = v[idx].mean(1) / ref[idx].mean(1)
    s.update(param_mse_ratio=float(v.mean()) / mse_pm, ratio_lo=float(np.percentile(r, 2.5)),
             ratio_hi=float(np.percentile(r, 97.5)),
             median_dist_to_postmean=float(np.median(flow_curve_distance(th[:, :3], pm, c))))
    return s, e


def summary():
    rows, npe_rows, seed_rows, cases = [], [], [], []
    for name in GENERATORS:
        cfg, te, c, pm, psd, sd_tr, th_true, mse_pm = _reference(name)
        s, e = _score(pm, c, pm, sd_tr, th_true, mse_pm)
        rows.append(dict(generator=name, estimator="exact posterior mean", arch="", N=np.nan, lam=np.nan, **s))
        f = OUT / f"regress_{name}.npz"
        if f.exists():
            z = dict(np.load(f, allow_pickle=True))
            recs = pd.DataFrame(list(z.pop("records")))
            for key, th in z.items():
                arch, n, lam = key.split("|")
                r = recs[recs.key == key]
                s, e = _score(th.mean(0), c, pm, sd_tr, th_true, mse_pm)
                single = [_score(t, c, pm, sd_tr, th_true, mse_pm)[0] for t in th]
                rows.append(dict(generator=name, estimator="regression network", arch=arch, N=int(n), lam=float(lam),
                                 n_params=int(r.n_params.iloc[0]), **s,
                                 single_median_min=min(q["median"] for q in single),
                                 single_median_max=max(q["median"] for q in single),
                                 train_time_s=float(r.train_time_s.sum()), mean_steps=float(r.steps.mean()),
                                 infer_ms_per_profile=float(r.infer_ms_per_profile.median())))
                cases.append(pd.DataFrame(dict(generator=name, estimator=f"{arch}, N = {n}, lambda = {lam}",
                                               condition_id=c.condition_id.values, err=e)))
        f = OUT / f"npe_{name}.npz"
        if f.exists():
            z = dict(np.load(f, allow_pickle=True))
            recs = pd.DataFrame(list(z.pop("records")))
            for key in sorted({k.rsplit("|", 1)[0] for k in z}):
                label, n = key.split("|")
                r = recs[recs.key == key]
                m, sd, q = z[key + "|mean"], z[key + "|sd"], z[key + "|q"]
                s, e = _score(m, c, pm, sd_tr, th_true, mse_pm)
                rows.append(dict(generator=name, estimator=label, arch="normalizing flow", N=int(n), lam=np.nan,
                                 n_params=int(r.n_params.iloc[0]), **s, train_time_s=float(r.train_time_s.sum()),
                                 infer_ms_per_profile=float(r.sample_ms_per_profile.median())))
                cases.append(pd.DataFrame(dict(generator=name, estimator=f"{label}, N = {n}",
                                               condition_id=c.condition_id.values, err=e)))
                d = dict(generator=name, estimator=label, N=int(n), median_err_posterior_mean=s["median"],
                         median_err_mean_curve=float(np.median(z[key + "|err_mean_curve"])),
                         param_mse_ratio=s["param_mse_ratio"])
                for j, k in enumerate(("beta", "n", "kappa")):
                    d[f"cover50_{k}"] = float(np.mean((th_true[:, j] >= q[1][:, j]) & (th_true[:, j] <= q[2][:, j])))
                    d[f"cover90_{k}"] = float(np.mean((th_true[:, j] >= q[0][:, j]) & (th_true[:, j] <= q[3][:, j])))
                    d[f"sd_ratio_{k}"] = float(np.median(sd[:, j] / psd[:, j]))
                    d[f"z_mean_{k}"] = float(np.median(np.abs(m[:, j] - pm[:, j]) / psd[:, j]))
                d.update(cover50=float(np.mean([d[f"cover50_{k}"] for k in ("beta", "n", "kappa")])),
                         cover90=float(np.mean([d[f"cover90_{k}"] for k in ("beta", "n", "kappa")])),
                         sd_ratio=float(np.median(sd[:, :3] / psd)), train_time_s=float(r.train_time_s.sum()),
                         epochs=float(r.epochs.mean()), sample_ms_per_profile=float(r.sample_ms_per_profile.median()))
                npe_rows.append(d)
        f = OUT / f"seeds_{name}.npz"
        if f.exists():
            th = np.load(f)["theta"]
            one = np.array([_score(t, c, pm, sd_tr, th_true, mse_pm)[0]["median"] for t in th])
            rng = derive_rng(cfg["seed"], "scaleup_seed_triples")
            tri = np.array([_score(th[rng.choice(len(th), 3, replace=False)].mean(0), c, pm, sd_tr, th_true,
                                   mse_pm)[0]["median"] for _ in range(200)])
            allm = _score(th.mean(0), c, pm, sd_tr, th_true, mse_pm)[0]
            mse = np.array([_score(t, c, pm, sd_tr, th_true, mse_pm)[0]["param_mse_ratio"] for t in th])
            seed_rows.append(dict(generator=name, varied="initialization", n=len(th), one_min=one.min(),
                                  one_median=np.median(one), one_max=one.max(), one_sd=one.std(ddof=1),
                                  mse_ratio_min=mse.min(), mse_ratio_median=np.median(mse), mse_ratio_max=mse.max(),
                                  three_min=tri.min(), three_median=np.median(tri), three_max=tri.max(),
                                  three_sd=tri.std(ddof=1), all_median=allm["median"],
                                  all_param_mse_ratio=allm["param_mse_ratio"]))
        f = OUT / f"trainsets_{name}.npz"
        if f.exists():
            th = np.load(f)["theta"]
            sc = [_score(t, c, pm, sd_tr, th_true, mse_pm)[0] for t in th]
            one, mse = np.array([q["median"] for q in sc]), np.array([q["param_mse_ratio"] for q in sc])
            seed_rows.append(dict(generator=name, varied="training set", n=len(th), one_min=one.min(),
                                  one_median=np.median(one), one_max=one.max(), one_sd=one.std(ddof=1),
                                  mse_ratio_min=mse.min(), mse_ratio_median=np.median(mse), mse_ratio_max=mse.max()))
    pd.set_option("display.width", 250)
    for t, fn in ((pd.DataFrame(rows), "summary.csv"), (pd.DataFrame(npe_rows), "npe_summary.csv"),
                  (pd.DataFrame(seed_rows), "seeds_summary.csv")):
        if len(t):
            t.to_csv(OUT / fn, index=False)
            print(t.round(4).to_string(index=False), "\n")
    if cases:
        pd.concat(cases, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["regress", "npe", "seeds", "trainsets", "summary"])
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--generators", nargs="*", help="train for these generators only (default: both)")
    a = ap.parse_args(argv)
    if a.generators and a.part != "summary":
        global GENERATORS
        GENERATORS = tuple(a.generators)
    if a.part == "regress":
        regress(a.only)
    else:
        {"npe": npe, "seeds": seeds, "trainsets": trainsets, "summary": summary}[a.part]()


if __name__ == "__main__":
    main()
