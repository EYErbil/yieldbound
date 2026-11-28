"""Square duct with power-law wall slip: inference when a table of the solver is not feasible (four shape parameters).

python -m src.duct_slip_study convergence   # solver: mesh and regularization checks (results/duct_slip/convergence.csv)
python -m src.duct_slip_study data          # 20,000 training, 1,000 validation (N = 28 mesh) and 300 test (N = 42) flows
python -m src.duct_slip_study emulator_sizes  # optional: validation error of four emulator sizes (the choice made)
python -m src.duct_slip_study train         # amortized inverse networks and forward emulators, N = 2,500 / 10,000 / 20,000
python -m src.duct_slip_study fit           # every route on the test profiles, all timings in one run
python -m src.duct_slip_study summary       # scores, intervals, paired differences, break-even numbers, table cost

Model (src/duct_slip.py): theta = (B, n, kappa, phi, q), u = a exp(-kappa / n) u*(x, y; B, n, phi, q), with
B = tau_y / tau_w, kappa = ln(K / tau_w), tau_w the mean wall shear stress, wall slip u*_s = S (tau*_wall)^q and
phi = S / u*_c0(B, n), where u*_c0 is the no-slip centreline velocity from the table of the no-slip study
(results/duct/emulator_N28.npz). phi is the slip velocity at the mean wall stress over the no-slip centreline velocity,
comparable to the slip ratio of the pipe study.

Prior: tau_y, K, n as configs/conf_noslip.yaml, B ~ U(0.05, 0.85), phi ~ U(0, 2), q ~ U(1, 3.5); filters as the
no-slip duct study (Metzner-Reed Re = 8 rho U^2 / tau_w <= 2100, centreline velocity 1 mm/s - 1 m/s), applied to the
solved flow. Measurements: 16 velocities, 8 equally spaced on the mid-plane from the axis to the wall and 8 on the
diagonal from the axis to the corner; Gaussian noise, standard deviation 1 % of the clean centreline velocity.

Routes: (1) amortized inverse network, (2) MAP fit with a neural emulator of the forward model trained on the same
simulations, (3) MAP fit that calls the solver, (4) a table of the solver (cost estimate only).
Every random number comes from src.config.derive_rng with the master seed of configs/conf_noslip.yaml.
"""
import argparse
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from src.config import ROOT, derive_rng, load_config
from src.data import ObsSet
from src.duct_slip import LEVELS, WARM_LEVELS, X8, SquareDuctSlip
from src.duct_study import A_HALF, NOISE, PRIOR_B, flow_err
from src.duct_study import BOX as BOX3
from src.duct_study import Emulator as NoSlipTable
from src.mlp import MLP, Adam, Standardizer, features, loss_and_grad_theta
from src.sample_synthetic import _draw

DATA = ROOT / "data" / "synthetic" / "duct_slip"
OUT = ROOT / "results" / "duct_slip"
CKPT = ROOT / "checkpoints" / "duct_slip"
CONFIG = "configs/conf_noslip.yaml"
NAMES = ("beta", "n", "kappa", "phi", "q")
SHAPE = ("beta", "n", "phi", "q")
PRIOR_PHI = {"dist": "uniform", "low": 0.0, "high": 2.0}
PRIOR_Q = {"dist": "uniform", "low": 1.0, "high": 3.5}
BOX = {**BOX3, "phi": [0.0, 3.0], "q": [0.5, 4.0]}
LO = np.array([BOX[k][0] for k in NAMES])
HI = np.array([BOX[k][1] for k in NAMES])
COUNTS = {"train": 20000, "val": 1000, "test": 300}
MESH = {"train": 28, "val": 28, "test": 42}
N_TRAIN = (2500, 10000, 20000)
N_SOLVER_TEST = 40
SEEDS = (0, 1, 2)
PROCS = 4
AMP_MAX = 4.0  # pre-screen only: bound on (u_c - u_c0) / S, the centreline gain per unit slip (measured: below 1.5)

_DUCT = {}


def _duct(N):
    if N not in _DUCT:
        _DUCT[N] = SquareDuctSlip(N)
    return _DUCT[N]


def _solve_task(args):
    """(B, n, S, q, N) -> (16 velocities u*, Q*, wall seconds, CPU seconds, Newton iterations, converged)."""
    B, n, S, q, N = args
    d = _duct(N)
    info = {}
    t0, c0 = time.perf_counter(), time.process_time()
    u = d.solve(B, n, S, q, info=info)
    dt, dc = time.perf_counter() - t0, time.process_time() - c0
    return d.measure(u), d.flow_rate(u), dt, dc, info["newton"], info["converged"]


def solve_many(rows, N, pool):
    out = pool.map(_solve_task, [(float(b), float(n), float(s), float(q), N) for b, n, s, q in rows], chunksize=16)
    return tuple(np.array([o[k] for o in out]) for k in range(6))


# ---------------------------------------------------------------------------------------------------------------
# solver checks
def convergence():
    """Mesh refinement and regularization: largest change of the 16 measured velocities, relative to the centreline
    velocity, against the N = 84 mesh; N = 28 against N = 42 (the training and test meshes); final eps 1e-4 against
    1e-5 (the bulk regularization inherited from src/duct.py); final d 1e-6 against 1e-8 (wall regularization)."""
    OUT.mkdir(parents=True, exist_ok=True)
    table = NoSlipTable()
    cases = ((0.3, 0.5, 1.0, 2.0), (0.2, 0.6, 0.3, 1.0), (0.6, 0.4, 2.0, 3.5), (0.1, 0.7, 2.0, 1.0),
             (0.5, 0.5, 0.05, 3.5), (0.8, 0.4, 1.5, 3.0), (0.85, 0.36, 0.5, 1.0))
    rows = []
    for B, n, phi, q in cases:
        S = phi * table(B, n)[0][0, 0]
        m, ms = {}, {}
        for N in (14, 28, 42, 56, 84):
            d = _duct(N)
            t0 = time.perf_counter()
            m[N] = d.measure(d.solve(B, n, S, q))
            ms[N] = 1e3 * (time.perf_counter() - t0)
        d = _duct(28)
        e5 = d.measure(d.solve(B, n, S, q, levels=LEVELS + ((3e-5, 1e-6), (1e-5, 1e-6))))
        d8 = d.measure(d.solve(B, n, S, q, levels=LEVELS + ((1e-4, 1e-8),)))
        rel = lambda a, b: float(np.abs(a - b).max() / b[0])
        rows.append(dict(B=B, n=n, phi=phi, q=q, **{f"mesh{N}_vs_84": rel(m[N], m[84]) for N in (14, 28, 42, 56)},
                         mesh28_vs_42=rel(m[28], m[42]), eps1e4_vs_1e5=rel(m[28], e5), d1e6_vs_1e8=rel(m[28], d8),
                         ms_mesh28=ms[28], ms_mesh42=ms[42]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "convergence.csv", index=False)
    pd.set_option("display.width", 250)
    print(df.to_string(float_format=lambda v: f"{v:.3g}"))


# ---------------------------------------------------------------------------------------------------------------
# simulated data
def _draw_batch(cfg, rng, table, b):
    """b prior draws; those that could pass the filters for some slip are kept (pre-screen without the solver).

    Slip only adds velocity, so a draw whose no-slip flow already violates the Reynolds or the upper velocity limit is
    out; one whose centreline velocity stays below the lower limit even with AMP_MAX times the nominal slip is out.
    The filters themselves are applied to the solved flow."""
    rho = cfg["fluid"]["rho"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    ty, K = _draw(cfg["prior"]["tau_y"], rng, b), _draw(cfg["prior"]["K"], rng, b)
    n, B = _draw(cfg["prior"]["n"], rng, b), _draw(PRIOR_B, rng, b)
    phi, q = _draw(PRIOR_PHI, rng, b), _draw(PRIOR_Q, rng, b)
    tw = ty / B
    kap = np.log(K / tw)
    u8, Q0 = table(B, n)
    uc0 = u8[:, 0]
    scale = A_HALF * np.exp(-kap / n)
    keep = ((8 * rho * (scale * Q0 / 4.0) ** 2 / tw <= cfg["fluid"]["Re_MR_max"]) & (scale * uc0 <= hi_u)
            & (scale * uc0 * (1.0 + AMP_MAX * phi) >= lo_u))
    df = pd.DataFrame(dict(tau_y=ty, K=K, n=n, beta=B, tau_w=tw, kappa=kap, phi=phi, q=q, uc0=uc0, S=phi * uc0))
    return df[keep].reset_index(drop=True)


def data():
    cfg = load_config(CONFIG)
    table = NoSlipTable()
    rho = cfg["fluid"]["rho"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log = {}
    t_all = time.perf_counter()
    with Pool(PROCS) as pool:
        for split in ("train", "val", "test"):
            rng = derive_rng(cfg["seed"], "duct_slip_conditions", split)
            target, N = COUNTS[split], MESH[split]
            cand, n_draws = [], 0

            def extend(m):
                nonlocal n_draws
                while sum(len(c) for c in cand) < m:
                    cand.append(_draw_batch(cfg, rng, table, 4096))
                    n_draws += 4096
                return pd.concat(cand, ignore_index=True)

            need, solved = int(np.ceil(target / 0.86)) + 16, 0
            U, Q, T, TC = np.zeros((0, 16)), np.zeros(0), np.zeros(0), np.zeros(0)
            IT, CV = np.zeros(0, int), np.zeros(0, bool)
            t0 = time.perf_counter()
            while True:
                c = extend(need).iloc[:need]
                u, qq, t, tc, it, cv = solve_many(c[["beta", "n", "S", "q"]].values[solved:need], N, pool)
                U, Q, T, TC = np.vstack([U, u]), np.r_[Q, qq], np.r_[T, t], np.r_[TC, tc]
                IT, CV = np.r_[IT, it], np.r_[CV, cv]
                solved = need
                scale = A_HALF * np.exp(-c.kappa.values / c.n.values)
                uc, Ub = scale * U[:, 0], scale * Q / 4.0
                Re = 8 * rho * Ub ** 2 / c.tau_w.values
                ok = (Re <= cfg["fluid"]["Re_MR_max"]) & (uc >= lo_u) & (uc <= hi_u) & CV
                if ok.sum() >= target:
                    break
                need = solved + int(np.ceil((target - ok.sum()) / 0.8)) + 16
            wall = time.perf_counter() - t0
            c = c.reset_index(drop=True)
            # centreline gain per unit slip, (u_c - u_c0) / S, where it is resolved (for phi below 0.05 the 1e-4
            # interpolation error of the no-slip table is not small against S); the pre-screen assumed AMP_MAX
            big = ok & (c.phi.values >= 0.05)
            amp = (U[big, 0] - c.uc0.values[big]) / c.S.values[big]
            idx = np.flatnonzero(ok)[:target]
            c["u_center"], c["U_bulk"], c["Re_MR"] = uc, Ub, Re
            c = c.iloc[idx].reset_index(drop=True)
            Ustar, Tk = U[idx], T[idx]
            c.insert(0, "condition_id", [f"ductslip_{split}_{i:05d}" for i in range(len(c))])
            c.insert(1, "material_id", c.condition_id)
            c["R"] = A_HALF
            c["G"] = 2 * c.tau_w / A_HALF
            c["split"] = split
            clean = (A_HALF * np.exp(-c.kappa.values / c.n.values))[:, None] * Ustar
            noisy = np.empty_like(clean)
            for i, cid in enumerate(c.condition_id):
                noisy[i] = clean[i] + derive_rng(cfg["seed"], "duct_slip_noise", cid).normal(0, NOISE * c.u_center[i], 16)
            c.to_csv(DATA / f"{split}_conditions.csv", index=False)
            np.savez(DATA / f"{split}_obs.npz", clean=clean, noisy=noisy, ustar=Ustar, solve_s=Tk)
            log[split] = dict(
                n=len(c), mesh=N, prior_draws=int(n_draws), solves=int(solved), solves_needed=int(idx[-1] + 1),
                accepted_of_solved=int(ok.sum()), not_converged=int((~CV).sum()), wall_s=wall, processes=PROCS,
                median_solve_ms=float(np.median(T) * 1e3), mean_solve_ms=float(np.mean(T) * 1e3),
                median_solve_cpu_ms=float(np.median(TC) * 1e3), mean_solve_cpu_ms=float(np.mean(TC) * 1e3),
                sum_solve_s=float(T.sum()), sum_solve_cpu_s=float(TC.sum()),
                median_newton_iterations=float(np.median(IT)), max_centreline_gain_per_slip=float(amp.max()),
                prescreen_bound=AMP_MAX)
            if split == "train":  # solves needed to obtain the first N accepted training flows
                log[split]["solves_for_first_n"] = {str(k): int(idx[k - 1] + 1) for k in N_TRAIN}
            print(split, log[split], flush=True)
    log["total"] = dict(solves=int(sum(log[s]["solves"] for s in ("train", "val", "test"))),
                        wall_s=time.perf_counter() - t_all,
                        sum_solve_cpu_s=float(sum(log[s]["sum_solve_cpu_s"] for s in ("train", "val", "test"))))
    json.dump(log, open(OUT / "generation_log.json", "w"), indent=1)
    print("total", log["total"], flush=True)


def load(split, n=None):
    c = pd.read_csv(DATA / f"{split}_conditions.csv")
    z = np.load(DATA / f"{split}_obs.npz")
    k = len(c) if n is None else n
    obs = ObsSet(conds=c.iloc[:k].reset_index(drop=True), x=np.r_[X8, X8], u_noisy=z["noisy"][:k],
                 u_clean=z["clean"][:k], m=16, noise=NOISE)
    obs.ustar = z["ustar"][:k]
    return obs


# ---------------------------------------------------------------------------------------------------------------
# route 1: amortized inverse network (architecture and training of the paper's networks, five outputs)
def train_inverse(cfg, tr, va, N, seed):
    """Two hidden layers of 64 SiLU units; inputs = velocities / their maximum and ln(maximum / a); outputs = theta in
    the box through a scaled sigmoid; squared loss on standardized theta, no physics term; Adam, early stopping on the
    validation loss. This is src.train_synthetic.train_one with lambda = 0 and theta = (B, n, kappa, phi, q)."""
    mc = cfg["mlp"]
    Xtr, vtr, atr = features(tr.x, tr.u_noisy, tr.conds.R.values)
    Xva, vva, ava = features(va.x, va.u_noisy, va.conds.R.values)
    thtr, thva = tr.conds[list(NAMES)].values, va.conds[list(NAMES)].values
    std = Standardizer(Xtr)
    Xtr_s, Xva_s = std(Xtr), std(Xva)
    th_sd = thtr.std(0)
    net = MLP(Xtr.shape[1], mc["hidden"], LO, HI, derive_rng(cfg["seed"], "duct_slip_mlp_init", N, seed))
    rng_batch = derive_rng(cfg["seed"], "duct_slip_mlp_batches", N, seed)
    opt = Adam(net.params(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    bs = mc["batch_size"]
    best, best_state, best_epoch, wait = np.inf, net.get_state(), 0, 0
    t0, c0 = time.perf_counter(), time.process_time()
    for epoch in range(mc["max_epochs"]):
        perm = rng_batch.permutation(len(Xtr_s))
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            th_hat, cache = net.forward(Xtr_s[idx])
            _, _, _, g = loss_and_grad_theta(th_hat, thtr[idx], th_sd, tr.x, vtr[idx], atr[idx], 0.0)
            gW, gb = net.backward(g, cache)
            opt.step(net.params(), gW + gb)
        vLp = loss_and_grad_theta(net.forward(Xva_s)[0], thva, th_sd, va.x, vva, ava, 0.0)[1]
        if vLp < best - 1e-7:
            best, best_state, best_epoch, wait = vLp, net.get_state(), epoch, 0
        else:
            wait += 1
            if wait >= mc["patience"]:
                break
    net.set_state(best_state)
    meta = dict(kind="inverse", N=N, seed=seed, hidden="x".join(map(str, mc["hidden"])), best_epoch=best_epoch,
                epochs_run=epoch + 1, val_loss=float(best), train_wall_s=time.perf_counter() - t0,
                train_cpu_s=time.process_time() - c0)
    return net, std, meta


def save_inverse(path, net, std, meta):
    np.savez(path, **{f"p{i}": p for i, p in enumerate(net.params())}, std_mu=std.mu, std_sd=std.sd, lo=net.lo,
             hi=net.hi, meta=json.dumps(meta))


class InverseEnsemble:
    """The amortized estimate: mean of the networks trained from the three initializations."""

    def __init__(self, N):
        self.members = []
        for seed in SEEDS:
            z = np.load(CKPT / f"inverse_N{N}_seed{seed}.npz")
            ps = [z[f"p{i}"] for i in range(sum(k.startswith("p") for k in z.files))]
            net = MLP(ps[0].shape[0], [w.shape[1] for w in ps[:len(ps) // 2 - 1]], z["lo"], z["hi"],
                      np.random.default_rng(0))
            net.set_state(ps)
            self.members.append((net, z["std_mu"], z["std_sd"]))

    def __call__(self, u, R):
        X, _, _ = features(None, u, R)
        return np.mean([net.forward((X - mu) / sd)[0] for net, mu, sd in self.members], axis=0)


# ---------------------------------------------------------------------------------------------------------------
# route 2: neural emulator of the forward model
# Width and depth: two hidden layers of 64 SiLU units, as the inverse network. On the validation set, with 20,000
# training flows, the median over conditions of the largest error of the 16 velocities was 0.020 % of the centreline
# velocity for 64x64, 0.016 % for 64x64x64, 0.018 % for 128x128 and 0.011 % for 128x128x128 (README.txt). All are
# far below the 1 % noise, so the smallest network was kept.
EMU_HIDDEN = (64, 64)
EMU = dict(lr=2e-3, batch_size=128, max_epochs=4000, plateau=40, factor=0.5, lr_min=2e-5)


class Net:
    """MLP with SiLU hidden layers and a linear output layer."""

    def __init__(self, sizes, rng):
        self.W, self.b = [], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            lim = np.sqrt(6.0 / (a + b))
            self.W.append(rng.uniform(-lim, lim, (a, b)))
            self.b.append(np.zeros(b))

    def forward(self, X, keep=False):
        hs, acts, sigs, h = [X], [], [], X
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            a = h @ W + b
            if k < len(self.W) - 1:
                s = 1.0 / (1.0 + np.exp(-a))
                h = a * s
                acts.append(a), sigs.append(s)
            else:
                h = a
            hs.append(h)
        return (h, (hs, acts, sigs)) if keep else h

    def backward(self, g, cache):
        hs, acts, sigs = cache
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for k in range(len(self.W) - 1, -1, -1):
            gW[k], gb[k] = hs[k].T @ g, g.sum(0)
            if k > 0:
                g = (g @ self.W[k].T) * (sigs[k - 1] * (1.0 + acts[k - 1] * (1.0 - sigs[k - 1])))
        return gW + gb

    def params(self):
        return self.W + self.b

    def get_state(self):
        return [p.copy() for p in self.params()]

    def set_state(self, state):
        k = len(self.W)
        self.W, self.b = [p.copy() for p in state[:k]], [p.copy() for p in state[k:]]


def emu_xy(obs):
    """Inputs (B, n, phi, q) and targets u*_k / (u*_c0(B, n) (1 + phi)), k = 1..16.

    u*_c0 (1 + phi) is what the centreline velocity would be if slip were a uniform shift, as in a pipe. It removes
    the orders of magnitude that u* spans over (B, n), so an error of the target is an error relative to the
    centreline velocity (the measured ratio u*_c / (u*_c0 (1 + phi)) lies between 1 and 1.25). u*_c0 comes from the
    table of the no-slip study, the same table that defines phi."""
    c = obs.conds
    return c[list(SHAPE)].values, obs.ustar / (c.uc0.values * (1.0 + c.phi.values))[:, None]


def train_emulator(cfg, tr, va, N, hidden=EMU_HIDDEN, seed=0, hp=EMU):
    """Mean squared error of the targets (one common scale for the 16 outputs), Adam with mini-batches, learning rate
    halved when the validation error has not improved for `plateau` epochs, stop below lr_min; best validation
    weights kept."""
    Xtr, Ytr = emu_xy(tr)
    Xva, Yva = emu_xy(va)
    xmu, xsd = Xtr.mean(0), Xtr.std(0)
    ymu, ysd = Ytr.mean(0), float(Ytr.std(0).mean())
    Xs, Ys, Xv, Yv = (Xtr - xmu) / xsd, (Ytr - ymu) / ysd, (Xva - xmu) / xsd, (Yva - ymu) / ysd
    net = Net([4, *hidden, 16], derive_rng(cfg["seed"], "duct_slip_emu_init", N, seed))
    rng_batch = derive_rng(cfg["seed"], "duct_slip_emu_batches", N, seed)
    opt = Adam(net.params(), lr=hp["lr"])
    bs = hp["batch_size"]
    best, best_state, best_epoch, wait = np.inf, net.get_state(), 0, 0
    t0, c0 = time.perf_counter(), time.process_time()
    for epoch in range(hp["max_epochs"]):
        perm = rng_batch.permutation(len(Xs))
        for s in range(0, len(perm), bs):
            idx = perm[s:s + bs]
            out, cache = net.forward(Xs[idx], keep=True)
            opt.step(net.params(), net.backward(2.0 * (out - Ys[idx]) / out.size, cache))
        v = float(np.mean((net.forward(Xv) - Yv) ** 2))
        if v < best * (1 - 1e-4):
            best, best_state, best_epoch, wait = v, net.get_state(), epoch, 0
        else:
            wait += 1
            if wait >= hp["plateau"]:
                opt.lr *= hp["factor"]
                wait = 0
                if opt.lr < hp["lr_min"]:
                    break
    net.set_state(best_state)
    meta = dict(kind="emulator", N=N, seed=seed, hidden="x".join(map(str, hidden)), best_epoch=best_epoch,
                epochs_run=epoch + 1, val_loss=float(best), val_rms_target=float(np.sqrt(best) * ysd),
                train_wall_s=time.perf_counter() - t0, train_cpu_s=time.process_time() - c0)
    return net, dict(xmu=xmu, xsd=xsd, ymu=ymu, ysd=ysd), meta


def save_emulator(path, net, sc, meta):
    np.savez(path, **{f"p{i}": p for i, p in enumerate(net.params())}, **sc, meta=json.dumps(meta))


class NeuralEmulator:
    """u*(16; B, n, phi, q) = u*_c0(B, n) (1 + phi) * MLP(B, n, phi, q)."""

    def __init__(self, N, table=None):
        z = np.load(CKPT / f"emulator_N{N}.npz")
        ps = [z[f"p{i}"] for i in range(sum(k.startswith("p") for k in z.files))]
        self.net = Net([1, 1], np.random.default_rng(0))
        self.net.W, self.net.b = ps[:len(ps) // 2], ps[len(ps) // 2:]
        self.xmu, self.xsd, self.ymu, self.ysd = z["xmu"], z["xsd"], z["ymu"], float(z["ysd"])
        self.table = table if table is not None else NoSlipTable()

    def ratio(self, X):
        return self.net.forward((np.atleast_2d(X) - self.xmu) / self.xsd) * self.ysd + self.ymu

    def ustar(self, X):
        X = np.atleast_2d(X)
        uc0 = self.table(X[:, 0], X[:, 1])[0][:, 0]
        return self.ratio(X) * (uc0 * (1.0 + X[:, 2]))[:, None]


EMU_SIZES = ((64, 64), (64, 64, 64), (128, 128), (128, 128, 128))


def _size_task(args):
    N, hidden = args
    cfg = load_config(CONFIG)
    tr, va = load("train", N), load("val")
    net, sc, meta = train_emulator(cfg, tr, va, N, hidden=hidden)
    X, Y = emu_xy(va)
    e = np.abs(net.forward((X - sc["xmu"]) / sc["xsd"]) * sc["ysd"] + sc["ymu"] - Y) / Y[:, :1]
    row = dict(N_train=N, hidden=meta["hidden"], epochs_run=meta["epochs_run"], train_cpu_s=meta["train_cpu_s"],
               median=float(np.median(e.max(1))), p95=float(np.quantile(e.max(1), 0.95)), max=float(e.max()))
    print(row, flush=True)
    return row


def emulator_sizes():
    """Width and depth of the emulator: validation error of four sizes at the smallest and the largest training set
    (largest error of the 16 velocities relative to the centreline velocity). The study uses EMU_HIDDEN."""
    OUT.mkdir(parents=True, exist_ok=True)
    with Pool(PROCS) as pool:
        rows = pool.map(_size_task, [(N, h) for N in (N_TRAIN[0], N_TRAIN[-1]) for h in EMU_SIZES], chunksize=1)
    pd.DataFrame(rows).to_csv(OUT / "emulator_sizes.csv", index=False)


def _ref_solve_ms(conds, k=20):
    """Median time of k cold solves on the N = 28 mesh in this process (the clock against which a run is read)."""
    d, ts = _duct(28), []
    for b, n, s, q in conds[["beta", "n", "S", "q"]].values[:k]:
        t0 = time.perf_counter()
        d.solve(b, n, s, q)
        ts.append(1e3 * (time.perf_counter() - t0))
    return float(np.median(ts))


def _train_task(args):
    kind, N, seed = args
    cfg = load_config(CONFIG)
    tr, va = load("train", N), load("val")
    ref0 = _ref_solve_ms(va.conds)
    if kind == "inverse":
        net, std, meta = train_inverse(cfg, tr, va, N, seed)
        meta["ref_solve_ms"] = 0.5 * (ref0 + _ref_solve_ms(va.conds))
        save_inverse(CKPT / f"inverse_N{N}_seed{seed}.npz", net, std, meta)
    else:
        net, sc, meta = train_emulator(cfg, tr, va, N)
        meta["ref_solve_ms"] = 0.5 * (ref0 + _ref_solve_ms(va.conds))
        save_emulator(CKPT / f"emulator_N{N}.npz", net, sc, meta)
    print(meta, flush=True)
    return meta


def train():
    """Nine inverse networks (three sizes, three initializations) and three emulators. Each task times 40 cold solves
    in its own process around the training, so that a training time can be read as a number of solves."""
    CKPT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = [("emulator", N, 0) for N in N_TRAIN[::-1]] + [("inverse", N, s) for N in N_TRAIN[::-1] for s in SEEDS]
    with Pool(PROCS) as pool:
        metas = pool.map(_train_task, tasks, chunksize=1)
    df = pd.DataFrame(metas).sort_values(["kind", "N", "seed"])
    df["train_solve_equivalents"] = 1e3 * df.train_wall_s / df.ref_solve_ms
    df.to_csv(OUT / "training_log.csv", index=False)
    print(df.to_string())


# ---------------------------------------------------------------------------------------------------------------
# MAP fits (routes 2 and 3)
class EmulatorForward:
    """u / a at the 16 sensors from the neural emulator; every call is one forward-model evaluation."""

    def __init__(self, emu):
        self.emu, self.calls = emu, 0

    def __call__(self, th):
        self.calls += 1
        B, n, k, phi, q = th
        return np.exp(-k / n) * self.emu.ustar(np.array([[B, n, phi, q]]))[0]


WARM_FAR = ((1e-3, 1e-3), (3e-4, 1e-4), (1e-4, 1e-6))
SPAN4 = np.array([BOX[k][1] - BOX[k][0] for k in SHAPE])


class SolverForward:
    """u / a at the 16 sensors from the solver (N = 28 mesh), with a cache and warm starts as Forward in
    src/duct_study.py: a new point starts from the nearest solved one, at the last continuation level when it is
    close (a finite-difference step) and three levels back otherwise. kappa only rescales, so it costs no solve."""

    def __init__(self, table, N=28):
        self.d, self.table = _duct(N), table
        self.calls, self.newton, self.seconds, self.keys, self.fields, self.meas = 0, 0, 0.0, [], [], {}

    def shape(self, B, n, phi, q):
        key = (round(float(B), 12), round(float(n), 12), round(float(phi), 12), round(float(q), 12))
        if key not in self.meas:
            t0 = time.perf_counter()
            S = phi * self.table(B, n)[0][0, 0]
            info = {}
            if self.keys:
                dist = np.abs((np.array(self.keys) - np.array(key)) / SPAN4).max(1)
                j = int(dist.argmin())
                u = self.d.solve(B, n, S, q, u0=self.fields[j], levels=WARM_LEVELS if dist[j] < 2e-3 else WARM_FAR,
                                 info=info)
            else:
                u = self.d.solve(B, n, S, q, info=info)
            self.keys.append(key), self.fields.append(u)
            self.meas[key] = self.d.measure(u)
            self.calls += 1
            self.newton += info["newton"]
            self.seconds += time.perf_counter() - t0
        return self.meas[key]

    def __call__(self, th):
        B, n, k, phi, q = th
        return np.exp(-k / n) * self.shape(B, n, phi, q)


def fit_map(v_obs, fwd, mu, sd, starts, lo=LO, hi=HI):
    """MAP estimate of theta from v = u / a: velocity residuals divided by 1 % of the largest measured velocity,
    Gaussian prior residuals (theta - mu) / sd, bounded trust-region least squares with finite-difference Jacobians
    (the settings of fit in src/duct_study.py). Returns one record per start."""
    sig = NOISE * max(np.max(np.abs(v_obs)), 1e-300)

    def res(th):
        return np.concatenate([(fwd(th) - v_obs) / sig, (th - mu) / sd])
    out = []
    for s in starts:
        t0, c0 = time.perf_counter(), fwd.calls
        r = least_squares(res, np.clip(s, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), method="trf", max_nfev=200,
                          diff_step=1e-4)
        out.append(dict(x=r.x, cost=float(r.cost), seconds=time.perf_counter() - t0, evals=fwd.calls - c0,
                        status=int(r.status)))
    return out


def three_starts(i):
    """Start 0 is the centre of the box; the other two are uniform in the box (the same for every method)."""
    rng = derive_rng(load_config(CONFIG)["seed"], "duct_slip_fit_starts", i)
    return [0.5 * (LO + HI)] + [rng.uniform(LO, HI) for _ in range(2)]


def _frame(method, route, N, c, th, extra=None):
    d = dict(method=method, route=route, N_train=N, condition_id=c.condition_id.values, beta=c.beta.values,
             n=c.n.values, kappa=c.kappa.values, phi=c.phi.values, q=c.q.values, B_hat=th[:, 0], n_hat=th[:, 1],
             kappa_hat=th[:, 2], phi_hat=th[:, 3], q_hat=th[:, 4], err=flow_err(th, c))
    d.update(extra or {})
    return pd.DataFrame(d)


def run_fits():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = load_config(CONFIG)
    table = NoSlipTable()
    tr_all, va, te = load("train"), load("val"), load("test")
    c = te.conds
    v_all = te.u_noisy / A_HALF
    rows, timing, checks = [], [], []
    t_run = time.perf_counter()

    def ref_solve():
        d, ts = _duct(28), []
        for b, n, s, q in va.conds[["beta", "n", "S", "q"]].values[:50]:
            t0 = time.perf_counter()
            d.solve(b, n, s, q)
            ts.append(1e3 * (time.perf_counter() - t0))
        return ts
    ref = ref_solve()  # repeated at the end of the run; the median of both is the clock of this run

    # prior-mean estimate: what the prior alone gives (no measurement)
    th_tr = tr_all.conds[list(NAMES)].values
    rows.append(_frame("Prior mean (no data)", 0, 0, c, np.tile(th_tr.mean(0), (len(c), 1))))

    # route 1: amortized inverse networks
    net_th, net_ms = {}, {}
    for N in N_TRAIN:
        ens = InverseEnsemble(N)
        R = c.R.values
        t1 = time.perf_counter()
        th = ens(te.u_noisy, R)
        batch_ms = 1e3 * (time.perf_counter() - t1) / len(c)
        single = []
        for i in range(100):
            t1 = time.perf_counter()
            ens(te.u_noisy[i:i + 1], R[i:i + 1])
            single.append(1e3 * (time.perf_counter() - t1))
        net_th[N], net_ms[N] = th, float(np.median(single))
        name = f"Network, N = {N}"
        rows.append(_frame(name, 1, N, c, th))
        timing.append(dict(method=name, route=1, N_train=N, n_profiles=len(c), ms_per_profile=float(np.median(single)),
                           ms_batched=batch_ms, forward_evals_per_profile=0.0, solver_calls_per_profile=0.0))
        print(name, f"median {np.median(rows[-1].err):.4f}, {np.median(single):.3f} ms", flush=True)

    # route 2: emulator accuracy, then MAP fits with the emulator
    for N in N_TRAIN:
        emu = NeuralEmulator(N, table)
        for label, obs in (("validation, N = 28 mesh", va), ("test, N = 42 mesh", te)):
            e = np.abs(emu.ustar(obs.conds[list(SHAPE)].values) - obs.ustar) / obs.ustar[:, :1]
            for stat, v in (("largest of the 16 velocities", e.max(1)), ("rms of the 16 velocities", np.sqrt((e ** 2).mean(1)))):
                checks.append(dict(N_train=N, heldout=label, n_conditions=len(v), error=stat, median=float(np.median(v)),
                                   p95=float(np.quantile(v, 0.95)), max=float(v.max())))
        x1 = c[list(SHAPE)].values[:1]
        ts = []
        for _ in range(1000):
            t1 = time.perf_counter()
            emu.ustar(x1)
            ts.append(1e3 * (time.perf_counter() - t1))
        emu_ms = float(np.median(ts))
        th_n = load("train", N).conds[list(NAMES)].values
        mu, sd = th_n.mean(0), th_n.std(0)
        lo_s, hi_s = LO.copy(), HI.copy()   # box cut to the range of the emulator's training inputs (kappa unchanged)
        for k in (0, 1, 3, 4):
            lo_s[k], hi_s[k] = th_n[:, k].min(), th_n[:, k].max()
        variants = (("3 starts", LO, HI, 3), ("1 start", LO, HI, 1), ("3 starts, training range", lo_s, hi_s, 3))
        res = {v[0]: [] for v in variants}
        for i in range(len(c)):
            st = three_starts(i)
            fwd = EmulatorForward(emu)
            full = fit_map(v_all[i], fwd, mu, sd, st)
            res["3 starts"].append(full)
            res["1 start"].append(full[:1])
            fwd = EmulatorForward(emu)
            res["3 starts, training range"].append(fit_map(v_all[i], fwd, mu, sd, st, lo_s, hi_s))
        for label, _, _, _ in variants:
            best = [min(r, key=lambda o: o["cost"]) for r in res[label]]
            th = np.array([b["x"] for b in best])
            secs = np.array([sum(o["seconds"] for o in r) for r in res[label]])
            evals = np.array([sum(o["evals"] for o in r) for r in res[label]])
            name = f"MAP, emulator, N = {N}, {label}"
            rows.append(_frame(name, 2, N, c, th, dict(cost=[b["cost"] for b in best], seconds=secs, evals=evals)))
            timing.append(dict(method=name, route=2, N_train=N, n_profiles=len(c), ms_per_profile=1e3 * float(np.median(secs)),
                               ms_batched=np.nan, forward_evals_per_profile=float(np.median(evals)),
                               solver_calls_per_profile=0.0, ms_per_forward_eval=emu_ms))
            print(name, f"median {np.median(rows[-1].err):.4f}, {1e3 * np.median(secs):.1f} ms, "
                  f"{np.median(evals):.0f} evaluations", flush=True)
        pd.DataFrame(checks).to_csv(OUT / "emulator_check.csv", index=False)

    # route 3: MAP fits that call the solver (first N_SOLVER_TEST test profiles)
    mu, sd = th_tr.mean(0), th_tr.std(0)
    cc = c.iloc[:N_SOLVER_TEST]
    for label in ("start at the box centre", f"start at the network estimate (N = {N_TRAIN[-1]})"):
        th, secs, calls, newton, solve_s, cost = [], [], [], [], [], []
        for i in range(N_SOLVER_TEST):
            fwd = SolverForward(table)
            st = [0.5 * (LO + HI)] if "centre" in label else [net_th[N_TRAIN[-1]][i]]
            r = fit_map(v_all[i], fwd, mu, sd, st)[0]
            th.append(r["x"]), secs.append(r["seconds"]), calls.append(fwd.calls), newton.append(fwd.newton)
            solve_s.append(fwd.seconds), cost.append(r["cost"])
        th, secs, calls = np.array(th), np.array(secs), np.array(calls)
        if "network" in label:  # the start has to be computed first
            secs = secs + 1e-3 * net_ms[N_TRAIN[-1]]
        name = f"MAP, solver, {label}"
        rows.append(_frame(name, 3, 0, cc, th, dict(cost=cost, seconds=secs, evals=calls, newton=newton)))
        timing.append(dict(method=name, route=3, N_train=0, n_profiles=len(cc), ms_per_profile=1e3 * float(np.median(secs)),
                           ms_batched=np.nan, forward_evals_per_profile=float(np.median(calls)),
                           solver_calls_per_profile=float(np.median(calls)),
                           ms_per_forward_eval=1e3 * float(np.sum(solve_s) / np.sum(calls)),
                           newton_per_solver_call=float(np.sum(newton) / np.sum(calls))))
        print(name, f"median {np.median(rows[-1].err):.4f}, {np.median(secs):.2f} s, {np.median(calls):.0f} solver calls",
              flush=True)
        pd.concat(rows, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)
    ref = ref + ref_solve()
    tim = pd.DataFrame(timing)
    tim["ref_cold_solve_ms"] = float(np.median(ref))
    tim["cold_solves_per_profile"] = tim.ms_per_profile / tim.ref_cold_solve_ms
    tim.to_csv(OUT / "timing.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)
    pd.DataFrame(checks).to_csv(OUT / "emulator_check.csv", index=False)
    print(f"fit run: {time.perf_counter() - t_run:.0f} s; cold solve {np.median(ref):.1f} ms", flush=True)


# ---------------------------------------------------------------------------------------------------------------
# scores, intervals, costs
N_BOOT = 10000
TABLE_NODES = (20, 40)


def _resamples(seed, subset, n):
    """Bootstrap indices over test profiles; one set per subset, so every method and every pair is resampled alike."""
    return derive_rng(seed, "duct_slip_bootstrap", subset, n).integers(0, n, (N_BOOT, n))


def _ci(v):
    return np.quantile(v, [0.025, 0.975])


def summary():
    cfg = load_config(CONFIG)
    seed = cfg["seed"]
    per = pd.read_csv(OUT / "per_case.csv")
    tim = pd.read_csv(OUT / "timing.csv")
    trn = pd.read_csv(OUT / "training_log.csv")
    gen = json.load(open(OUT / "generation_log.json"))
    methods = list(dict.fromkeys(per.method))
    sub_ids = per[per.route == 3].condition_id.unique()
    truth = ["beta", "n", "kappa", "phi", "q"]
    hat = ["B_hat", "n_hat", "kappa_hat", "phi_hat", "q_hat"]

    def subset(meth, label):
        g = per[per.method == meth]
        return g if label == "all test" else g[g.condition_id.isin(sub_ids)]

    # --- accuracy -------------------------------------------------------------------------------------------
    rows = []
    for meth in methods:
        for label in ("all test", "solver subset"):
            g = subset(meth, label)
            if g.route.iloc[0] == 3 and label == "all test":
                continue
            e = g.err.values
            lo, hi = _ci(np.median(e[_resamples(seed, label, len(e))], axis=1))
            row = dict(method=meth, route=int(g.route.iloc[0]), N_train=int(g.N_train.iloc[0]), subset=label, n=len(e),
                       median=np.median(e), median_lo=lo, median_hi=hi, rms=np.sqrt(np.mean(e ** 2)),
                       share_gt_10pct=np.mean(e > 0.1))
            for t, h in zip(truth, hat):
                row[f"medae_{t}"] = np.median(np.abs(g[h].values - g[t].values))
            for t, h in (("phi", "phi_hat"), ("q", "q_hat")):
                row[f"corr_{t}"] = np.corrcoef(g[h].values, g[t].values)[0, 1] if g[h].std() > 0 else np.nan
            rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary.csv", index=False)

    # --- paired differences ---------------------------------------------------------------------------------
    pairs = []
    for N in N_TRAIN:
        for v in ("3 starts", "1 start", "3 starts, training range"):
            pairs.append((f"Network, N = {N}", f"MAP, emulator, N = {N}, {v}", "all test"))
        pairs.append((f"MAP, emulator, N = {N}, 1 start", f"MAP, emulator, N = {N}, 3 starts", "all test"))
        pairs.append((f"MAP, emulator, N = {N}, 3 starts, training range", f"MAP, emulator, N = {N}, 3 starts", "all test"))
    solver = [m for m in methods if m.startswith("MAP, solver")]
    for N in N_TRAIN:
        pairs.append((f"Network, N = {N}", solver[0], "solver subset"))
        pairs.append((f"MAP, emulator, N = {N}, 3 starts", solver[0], "solver subset"))
        pairs.append((f"MAP, emulator, N = {N}, 1 start", solver[0], "solver subset"))
    pairs.append((solver[1], solver[0], "solver subset"))
    rows = []
    for a, b, label in pairs:
        ga, gb = subset(a, label).set_index("condition_id"), subset(b, label).set_index("condition_id")
        gb = gb.loc[ga.index]
        ea, eb = ga.err.values, gb.err.values
        idx = _resamples(seed, label, len(ea))
        d = ea - eb
        l1, h1 = _ci(np.median(ea[idx], axis=1) - np.median(eb[idx], axis=1))
        l2, h2 = _ci(np.median(d[idx], axis=1))
        l3, h3 = _ci(np.mean(ea[idx] > 0.1, axis=1) - np.mean(eb[idx] > 0.1, axis=1))
        l4, h4 = _ci(np.sqrt(np.mean(ea[idx] ** 2, axis=1)) - np.sqrt(np.mean(eb[idx] ** 2, axis=1)))
        dth = np.abs(ga[hat].values - gb[hat].values).max(1)
        rows.append(dict(a=a, b=b, subset=label, n=len(d), median_a=np.median(ea), median_b=np.median(eb),
                         diff_of_medians=np.median(ea) - np.median(eb), diff_of_medians_lo=l1, diff_of_medians_hi=h1,
                         median_of_diffs=np.median(d), median_of_diffs_lo=l2, median_of_diffs_hi=h2,
                         share_a_lower=np.mean(ea < eb),
                         diff_share_gt_10pct=np.mean(ea > 0.1) - np.mean(eb > 0.1), diff_share_gt_10pct_lo=l3,
                         diff_share_gt_10pct_hi=h3,
                         diff_rms=np.sqrt(np.mean(ea ** 2)) - np.sqrt(np.mean(eb ** 2)), diff_rms_lo=l4, diff_rms_hi=h4,
                         share_same_estimate=np.mean(dth < 1e-3), median_max_abs_dtheta=np.median(dth)))
    paired = pd.DataFrame(rows)
    paired.to_csv(OUT / "paired.csv", index=False)

    # --- costs ----------------------------------------------------------------------------------------------
    tim = tim[[k for k in tim.columns if not k.startswith("offline_")]].copy()
    ref_s = float(tim.ref_cold_solve_ms.iloc[0]) / 1e3
    val_solves = gen["val"]["solves_needed"]

    def offline(route, N):
        if route == 1 or route == 3:
            t = trn[(trn.kind == "inverse") & (trn.N == N)]
        else:
            t = trn[(trn.kind == "emulator") & (trn.N == N)]
        return (gen["train"]["solves_for_first_n"][str(N)] + val_solves, float(t.train_wall_s.sum()),
                float(t.train_cpu_s.sum()), float(t.train_solve_equivalents.sum()))
    off = []
    for _, r in tim.iterrows():
        if r.route == 3 and "network" not in r.method:
            off.append((0, 0.0, 0.0, 0.0))
        else:
            off.append(offline(r.route, int(r.N_train) if r.route != 3 else N_TRAIN[-1]))
    tim["offline_solves"] = [o[0] for o in off]
    tim["offline_train_s"] = [o[1] for o in off]
    tim["offline_train_cpu_s"] = [o[2] for o in off]
    tim["offline_train_cold_solves"] = [o[3] for o in off]
    tim["offline_total_cold_solves"] = tim.offline_solves + tim.offline_train_cold_solves
    tim["offline_total_s"] = tim.offline_total_cold_solves * ref_s
    tim["cold_solves_per_profile"] = tim.ms_per_profile / tim.ref_cold_solve_ms
    fastest = tim.ms_per_profile.min()
    tim["time_ratio_to_fastest"] = tim.ms_per_profile / fastest
    tim.to_csv(OUT / "timing.csv", index=False)

    t = tim.set_index("method")
    rows = []

    def be(a, b):
        """a: the route with the larger offline cost. Number of profiles beyond which a is cheaper in total."""
        oa, ob = t.loc[a, "offline_total_cold_solves"], t.loc[b, "offline_total_cold_solves"]
        ca, cb = t.loc[a, "cold_solves_per_profile"], t.loc[b, "cold_solves_per_profile"]
        if oa < ob:
            a, b, oa, ob, ca, cb = b, a, ob, oa, cb, ca
        n = (oa - ob) / (cb - ca) if cb > ca else np.inf
        rows.append(dict(more_offline=a, less_offline=b, offline_a_cold_solves=oa, offline_b_cold_solves=ob,
                         per_profile_a_cold_solves=ca, per_profile_b_cold_solves=cb, breakeven_profiles=n))
    for N in N_TRAIN:
        be(f"Network, N = {N}", solver[0])
        be(f"MAP, emulator, N = {N}, 1 start", solver[0])
        be(f"MAP, emulator, N = {N}, 3 starts", solver[0])
        be(f"Network, N = {N}", f"MAP, emulator, N = {N}, 1 start")
        be(f"Network, N = {N}", f"MAP, emulator, N = {N}, 3 starts")
    for N in N_TRAIN[1:]:
        be(f"Network, N = {N}", f"MAP, emulator, N = {N_TRAIN[0]}, 1 start")
    be(solver[1], solver[0])
    brk = pd.DataFrame(rows)
    brk.to_csv(OUT / "breakeven.csv", index=False)

    # --- table (not run) ------------------------------------------------------------------------------------
    calls = float(t.loc[solver[0], "solver_calls_per_profile"])
    fit_cold = float(t.loc[solver[0], "cold_solves_per_profile"])
    gen_ms, gen_cpu_ms = gen["train"]["median_solve_ms"], gen["train"]["median_solve_cpu_ms"]
    spent = gen["train"]["solves_for_first_n"][str(N_TRAIN[-1])] + val_solves
    rows = []
    for k in TABLE_NODES:
        ns = k ** 4
        rows.append(dict(nodes_per_parameter=k, solves=ns, ms_per_solve_generation=gen_ms,
                         cpu_ms_per_solve_generation=gen_cpu_ms, cpu_hours_generation=ns * gen_cpu_ms / 3.6e6,
                         ms_per_solve_fit_run=1e3 * ref_s, hours_fit_run_clock=ns * ref_s / 3600.0,
                         ratio_to_solves_for_20000_simulations=ns / spent,
                         solver_fits_for_same_solver_calls=ns / calls, solver_fits_for_same_time=ns / fit_cold))
    tab = pd.DataFrame(rows)
    tab.to_csv(OUT / "table_cost.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    pd.set_option("display.max_columns", 40)
    f4 = lambda v: f"{v:.4g}"
    print(summ.to_string(float_format=f4))
    print(paired.to_string(float_format=f4))
    print(tim.to_string(float_format=f4))
    print(brk.to_string(float_format=f4))
    print(tab.to_string(float_format=f4))
    print(pd.read_csv(OUT / "emulator_check.csv").to_string(float_format=f4))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["convergence", "data", "emulator_sizes", "train", "fit", "summary"])
    a = ap.parse_args(argv)
    {"convergence": convergence, "data": data, "emulator_sizes": emulator_sizes, "train": train, "fit": run_fits,
     "summary": summary}[a.part]()


if __name__ == "__main__":
    main()
