"""Square duct: inference when the forward model has no closed form (post hoc; analysis plan fixed before it was run).

python -m src.duct_study emulator    # solver outputs on a (B, n) grid (forward emulator for fits and pre-screening)
python -m src.duct_study data        # training (10,000) and validation (1000) profiles on the N = 28 mesh, test (500) on
                                     # the finer N = 42 mesh (synthetic data are not generated with the inversion model)
python -m src.duct_study fit         # networks, LS/MAP with the emulator, LS/MAP with the solver in the loop
python -m src.duct_study summary

Geometry and scaling (src/duct.py): square duct of side 2a, a = 7.5 mm, mean wall shear stress tau_w = G a / 2,
theta = (B, n, kappa) with B = tau_y / tau_w and kappa = ln(K / tau_w); u = a exp(-kappa / n) u*(x; B, n).
Prior as the pipe study (tau_y, K, n) with B ~ U(0.05, 0.85); filters: Metzner-Reed Re = 8 rho U^2 / tau_w <= 2100 and
centreline velocity 1 mm/s - 1 m/s. Sensors: m = 8 on the mid-plane from the axis to the wall, Gaussian noise 1 % of
the clean centreline velocity. Networks: pipe architecture and training, physics loss off (lambda = 0), 3 seeds.
"""
import argparse
import copy
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator
from scipy.optimize import least_squares

from src.config import ROOT, derive_rng, load_config
from src.data import ObsSet
from src.duct import SquareDuct
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.sample_synthetic import _draw
from src.train_synthetic import train_one

DATA = ROOT / "data" / "synthetic" / "duct"
OUT = ROOT / "results" / "duct"
A_HALF = 0.0075
X8 = np.arange(8) / 7
NOISE = 0.01
PRIOR_B = {"dist": "uniform", "low": 0.05, "high": 0.85}
BOX = {"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0]}
B_GRID = np.linspace(0.0, 0.95, 39)
N_GRID = np.linspace(0.2, 1.2, 41)
COUNTS = {"train": 10000, "val": 1000, "test": 500}
MESH = {"train": 28, "val": 28, "test": 42}
N_SOLVER_TEST = 100   # test profiles fitted with the solver in the loop (cost)
SEEDS = (0, 1, 2)

_DUCT = {}


def _duct(N):
    if N not in _DUCT:
        _DUCT[N] = SquareDuct(N)
    return _DUCT[N]


def _solve_task(args):
    """(B, n, N) -> (u*(x_0..x_7) on the mid-plane, Q*, seconds)."""
    B, n, N = args
    d = _duct(N)
    t0 = time.perf_counter()
    u = d.solve(B, n)
    return d.midplane(u, X8), d.flow_rate(u), time.perf_counter() - t0


def solve_many(pairs, N, procs=2):
    with Pool(procs) as pool:
        out = pool.map(_solve_task, [(float(b), float(n), N) for b, n in pairs], chunksize=8)
    U = np.array([o[0] for o in out])
    Q = np.array([o[1] for o in out])
    T = np.array([o[2] for o in out])
    return U, Q, T


# ---------------------------------------------------------------------------------------------------------------
def emulator():
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = [(b, n) for b in B_GRID for n in N_GRID]
    t0 = time.perf_counter()
    U, Q, T = solve_many(pairs, 28)
    wall = time.perf_counter() - t0
    np.savez(OUT / "emulator_N28.npz", B=B_GRID, n=N_GRID, u=U.reshape(len(B_GRID), len(N_GRID), 8),
             Q=Q.reshape(len(B_GRID), len(N_GRID)), solve_s=T.reshape(len(B_GRID), len(N_GRID)))
    print(f"emulator: {len(pairs)} solves, median {np.median(T)*1e3:.0f} ms, wall {wall:.0f} s on 2 processes")


class Emulator:
    """Cubic interpolation of log u*(x_k) (k = 0..6; the wall value is 0) and log Q* over the (B, n) grid."""

    def __init__(self):
        z = np.load(OUT / "emulator_N28.npz")
        self.lo = np.array([z["B"][0], z["n"][0]])
        self.hi = np.array([z["B"][-1], z["n"][-1]])
        self.fu = RegularGridInterpolator((z["B"], z["n"]), np.log(np.maximum(z["u"][..., :7], 1e-300)),
                                          method="cubic")
        self.fq = RegularGridInterpolator((z["B"], z["n"]), np.log(z["Q"]), method="cubic")

    def __call__(self, B, n):
        pts = np.column_stack([np.clip(np.atleast_1d(B), self.lo[0], self.hi[0]),
                               np.clip(np.atleast_1d(n), self.lo[1], self.hi[1])])
        u = np.exp(self.fu(pts))
        return np.concatenate([u, np.zeros((len(u), 1))], axis=1), np.exp(self.fq(pts))


# ---------------------------------------------------------------------------------------------------------------
def _draw_conditions(cfg, split, n_target, emu, rng):
    """Prior draws kept by the laminar and measurability filters, pre-screened with the emulator; the exact solver is
    then run on the accepted draws only (the filter is re-applied with the solver output)."""
    rho = cfg["fluid"]["rho"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    out = []
    while sum(len(o) for o in out) < int(n_target * 1.15):
        b = 4 * n_target
        ty, K = _draw(cfg["prior"]["tau_y"], rng, b), _draw(cfg["prior"]["K"], rng, b)
        n, B = _draw(cfg["prior"]["n"], rng, b), _draw(PRIOR_B, rng, b)
        tw = ty / B
        kap = np.log(K / tw)
        u8, Q = emu(B, n)
        scale = A_HALF * np.exp(-kap / n)
        uc, U = scale * u8[:, 0], scale * Q / 4.0
        ok = (8 * rho * U ** 2 / tw <= cfg["fluid"]["Re_MR_max"]) & (uc >= lo_u) & (uc <= hi_u)
        out.append(pd.DataFrame(dict(tau_y=ty[ok], K=K[ok], n=n[ok], beta=B[ok], tau_w=tw[ok], kappa=kap[ok])))
    # only 15 % more than needed are solved exactly (the emulator agrees with the solver to 1e-4)
    return pd.concat(out, ignore_index=True).iloc[:int(n_target * 1.15)].reset_index(drop=True)


def data():
    cfg = load_config("configs/conf_noslip.yaml")
    emu = Emulator()
    rho = cfg["fluid"]["rho"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    log = {}
    for split in ("train", "val", "test"):
        rng = derive_rng(cfg["seed"], "duct_conditions", split)
        c = _draw_conditions(cfg, split, COUNTS[split], emu, rng)
        t0 = time.perf_counter()
        U, Q, T = solve_many(c[["beta", "n"]].values, MESH[split])
        wall = time.perf_counter() - t0
        scale = A_HALF * np.exp(-c.kappa.values / c.n.values)
        c["u_center"], c["U_bulk"] = scale * U[:, 0], scale * Q / 4.0
        ok = ((8 * rho * c.U_bulk ** 2 / c.tau_w <= cfg["fluid"]["Re_MR_max"]) & (c.u_center >= lo_u)
              & (c.u_center <= hi_u)).values
        c, U, T = c[ok].iloc[:COUNTS[split]].reset_index(drop=True), U[ok][:COUNTS[split]], T[ok][:COUNTS[split]]
        c.insert(0, "condition_id", [f"duct_{split}_{i:05d}" for i in range(len(c))])
        c.insert(1, "material_id", c.condition_id)
        c["R"] = A_HALF
        c["G"] = 2 * c.tau_w / A_HALF
        c["split"] = split
        clean = (A_HALF * np.exp(-c.kappa.values / c.n.values))[:, None] * U
        noisy = np.empty_like(clean)
        for i, cid in enumerate(c.condition_id):
            noisy[i] = clean[i] + derive_rng(cfg["seed"], "duct_noise", cid).normal(0, NOISE * c.u_center[i], 8)
        c.to_csv(DATA / f"{split}_conditions.csv", index=False)
        np.savez(DATA / f"{split}_obs.npz", clean=clean, noisy=noisy, solve_s=T)
        log[split] = dict(n=len(c), mesh=MESH[split], solves=int(len(ok)), accepted=int(ok.sum()),
                          wall_s=wall, median_solve_ms=float(np.median(T) * 1e3))
        print(split, log[split], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(log, open(OUT / "generation_log.json", "w"), indent=1)


def load(split, n=None):
    c = pd.read_csv(DATA / f"{split}_conditions.csv")
    z = np.load(DATA / f"{split}_obs.npz")
    k = len(c) if n is None else n
    return ObsSet(conds=c.iloc[:k].reset_index(drop=True), x=X8, u_noisy=z["noisy"][:k], u_clean=z["clean"][:k], m=8,
                  noise=NOISE)


# ---------------------------------------------------------------------------------------------------------------
def duct_cfg():
    cfg = load_config("configs/conf_noslip.yaml")
    d = copy.deepcopy(cfg)
    d["name"] = "duct"
    d["theta_box"] = dict(BOX)
    return d


def flow_err(th, c):
    """Flow-curve error over the two decades below the shear rate at the mean wall shear stress."""
    ty, K, n = th[:, 0] * c.tau_w.values, np.exp(th[:, 2]) * c.tau_w.values, th[:, 1]
    return flow_curve_log_rms(ty, K, n, c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)


class Forward:
    """u(x_k; theta) / a for the fits, from the emulator or from the solver (with a cache and warm starts)."""

    def __init__(self, kind):
        self.kind, self.calls, self.cache = kind, 0, {}
        if kind == "emulator":
            self.emu = Emulator()
        else:
            self.d = _duct(28)

    def shape(self, B, n):
        if self.kind == "emulator":
            return self.emu(B, n)[0][0]
        key = (round(float(B), 12), round(float(n), 12))
        if key not in self.cache:
            self.calls += 1
            if self.cache:
                near = min(self.cache, key=lambda k: (k[0] - B) ** 2 + (k[1] - n) ** 2)
                u = self.d.solve(B, n, u0=self.cache[near][1], eps_levels=(1e-3, 3e-4, 1e-4))
            else:
                u = self.d.solve(B, n)
            self.cache[key] = (self.d.midplane(u, X8), u)
        return self.cache[key][0]

    def __call__(self, th):
        B, n, k = th
        return np.exp(-k / n) * self.shape(B, n)


def fit(v_obs, fwd, prior=None, starts=None, rng=None):
    """LS / MAP in theta = (B, n, kappa) on v = u / a; the same residual scaling as the pipe fits."""
    lo = np.array([BOX["beta"][0], BOX["n"][0], BOX["kappa"][0]])
    hi = np.array([BOX["beta"][1], BOX["n"][1], BOX["kappa"][1]])
    scale = max(np.max(np.abs(v_obs)), 1e-300)

    def res(th):
        r = (fwd(th) - v_obs) / scale
        if prior is not None:
            r = np.concatenate([r * scale / (NOISE * scale), (th - prior["mu"]) / prior["sd"]])
        return r
    if starts is None:
        rng = rng if rng is not None else np.random.default_rng(0)
        starts = [0.5 * (lo + hi)] + [rng.uniform(lo, hi) for _ in range(2)]
    best = None
    for s in starts:
        r = least_squares(res, np.clip(s, lo + 1e-9, hi - 1e-9), bounds=(lo, hi), method="trf", max_nfev=200,
                          diff_step=1e-4)
        if best is None or r.cost < best.cost:
            best = r
    return best.x


def run_fits():
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = duct_cfg()
    va, te = load("val"), load("test")
    tr_all = load("train")
    rows, timing, metas = [], [], []
    c = te.conds
    # networks
    for N in (2500, 10000):
        tr = load("train", N)
        nets, t0 = [], time.perf_counter()
        for seed in SEEDS:
            net, std, _, meta, _ = train_one(cfg, 0.0, seed, tr=tr, va=va)
            nets.append((net, std))
            metas.append(dict(N=N, **meta))
        train_s = time.perf_counter() - t0
        X, _, _ = features(X8, te.u_noisy, c.R.values)
        t1 = time.perf_counter()
        th = np.mean([net.forward(std(X))[0] for net, std in nets], axis=0)
        batch_ms = 1e3 * (time.perf_counter() - t1) / len(X)
        single = []
        for i in range(100):
            t1 = time.perf_counter()
            f, _, _ = features(X8, te.u_noisy[i:i + 1], c.R.values[i:i + 1])
            np.mean([net.forward(std(f))[0] for net, std in nets], axis=0)
            single.append(1e3 * (time.perf_counter() - t1))
        name = f"Network, N = {N}"
        rows.append(pd.DataFrame(dict(method=name, condition_id=c.condition_id, beta=c.beta, err=flow_err(th, c),
                                      B_hat=th[:, 0], n_hat=th[:, 1], kappa_hat=th[:, 2])))
        timing.append(dict(method=name, ms_per_profile=float(np.median(single)), ms_batched=batch_ms,
                           solver_calls_per_profile=0, offline_solves=N, offline_train_s=train_s))
        print(name, f"median {np.median(rows[-1].err):.4f}", flush=True)
    # Gaussian prior of the training parameters (as in the pipe MAP fits)
    th_tr = tr_all.conds[["beta", "n", "kappa"]].values
    prior = dict(mu=th_tr.mean(0), sd=th_tr.std(0))
    v_all = te.u_noisy / A_HALF
    # fits with the emulator (all test profiles)
    for meth, pr in (("LS, emulator", None), ("MAP, emulator", prior)):
        fwd = Forward("emulator")
        th, ts = [], []
        for i in range(len(c)):
            t1 = time.perf_counter()
            th.append(fit(v_all[i], fwd, pr, rng=derive_rng(20261029, "duct_fit", meth, i)))
            ts.append(1e3 * (time.perf_counter() - t1))
        th = np.array(th)
        rows.append(pd.DataFrame(dict(method=meth, condition_id=c.condition_id, beta=c.beta, err=flow_err(th, c),
                                      B_hat=th[:, 0], n_hat=th[:, 1], kappa_hat=th[:, 2])))
        timing.append(dict(method=meth, ms_per_profile=float(np.median(ts)), ms_batched=np.nan,
                           solver_calls_per_profile=0, offline_solves=len(B_GRID) * len(N_GRID), offline_train_s=0.0))
        print(meth, f"median {np.median(rows[-1].err):.4f}, {np.median(ts):.1f} ms", flush=True)
    # fits with the solver in the loop (first N_SOLVER_TEST test profiles)
    net_th = rows[1][["B_hat", "n_hat", "kappa_hat"]].values  # network, N = 10,000
    for meth, pr, start in (("LS, solver", None, "3"), ("MAP, solver", prior, "3"),
                            ("MAP, solver, network start", prior, "net")):
        th, ts, calls = [], [], []
        for i in range(N_SOLVER_TEST):
            fwd = Forward("solver")
            t1 = time.perf_counter()
            st = [net_th[i]] if start == "net" else None
            th.append(fit(v_all[i], fwd, pr, starts=st, rng=derive_rng(20261029, "duct_fit", meth, i)))
            ts.append(time.perf_counter() - t1)
            calls.append(fwd.calls)
        th = np.array(th)
        cc = c.iloc[:N_SOLVER_TEST]
        rows.append(pd.DataFrame(dict(method=meth, condition_id=cc.condition_id, beta=cc.beta, err=flow_err(th, cc),
                                      B_hat=th[:, 0], n_hat=th[:, 1], kappa_hat=th[:, 2])))
        timing.append(dict(method=meth, ms_per_profile=1e3 * float(np.median(ts)), ms_batched=np.nan,
                           solver_calls_per_profile=float(np.median(calls)), offline_solves=0, offline_train_s=0.0))
        print(meth, f"median {np.median(rows[-1].err):.4f}, {np.median(ts):.1f} s, {np.median(calls):.0f} solves",
              flush=True)
        pd.concat(rows, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)
        pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)
    pd.DataFrame(timing).to_csv(OUT / "timing.csv", index=False)
    pd.DataFrame(metas).to_csv(OUT / "network_meta.csv", index=False)


def _onestart_task(args):
    i, v, mu, sd = args
    lo = np.array([BOX["beta"][0], BOX["n"][0], BOX["kappa"][0]])
    hi = np.array([BOX["beta"][1], BOX["n"][1], BOX["kappa"][1]])
    fwd = Forward("solver")
    t0 = time.perf_counter()
    th = fit(v, fwd, dict(mu=mu, sd=sd), starts=[0.5 * (lo + hi)])
    return dict(i=i, calls=fwd.calls, seconds=time.perf_counter() - t0, B_hat=th[0], n_hat=th[1], kappa_hat=th[2])


def onestart(procs=3):
    """MAP fits with the solver from a single start at the centre of the box, on the profiles of the three-start
    fits. The pipe fits are timed with one start (Table 2), so the duct needs the same number. Solver calls are
    counted, which does not depend on the load of the machine; results/duct/onestart.csv."""
    from concurrent.futures import ProcessPoolExecutor
    if (DATA / "test_conditions.csv").exists():
        te, tr_all = load("test"), load("train")
        c = te.conds.iloc[:N_SOLVER_TEST]
        th_tr = tr_all.conds[["beta", "n", "kappa"]].values
        v_all = te.u_noisy / A_HALF
    else:
        # The simulated duct data are not stored. Every prior draw passed the exact filter when they were generated
        # (results/duct/generation_log.json: accepted = solves), so the conditions are the first draws of each split
        # and only the test profiles needed here have to be solved again.
        cfg = load_config("configs/conf_noslip.yaml")
        emu = Emulator()
        gen = json.load(open(OUT / "generation_log.json"))
        assert all(gen[k]["accepted"] == gen[k]["solves"] for k in ("train", "test"))
        tr_c = _draw_conditions(cfg, "train", COUNTS["train"], emu, derive_rng(cfg["seed"], "duct_conditions", "train"))
        th_tr = tr_c.iloc[:COUNTS["train"]][["beta", "n", "kappa"]].values
        c = _draw_conditions(cfg, "test", COUNTS["test"], emu, derive_rng(cfg["seed"], "duct_conditions", "test"))
        c = c.iloc[:N_SOLVER_TEST].reset_index(drop=True)
        U, _, _ = solve_many(c[["beta", "n"]].values, MESH["test"], procs=procs)
        c.insert(0, "condition_id", [f"duct_test_{i:05d}" for i in range(len(c))])
        clean = (A_HALF * np.exp(-c.kappa.values / c.n.values))[:, None] * U
        v_all = np.empty_like(clean)
        for i, cid in enumerate(c.condition_id):
            v_all[i] = clean[i] + derive_rng(cfg["seed"], "duct_noise", cid).normal(0, NOISE * clean[i, 0], 8)
        v_all = v_all / A_HALF
        c["tau_w"] = c.tau_w.values
    stored = pd.read_csv(OUT / "per_case.csv")
    stored = stored[stored.method == "MAP, solver"]
    assert np.allclose(stored.beta.values, c.beta.values[:len(stored)], atol=1e-12), "not the stored test conditions"
    mu, sd = th_tr.mean(0), th_tr.std(0)
    with ProcessPoolExecutor(procs) as ex:
        res = list(ex.map(_onestart_task, [(i, v_all[i], mu, sd) for i in range(N_SOLVER_TEST)]))
    d = pd.DataFrame(res).sort_values("i")
    th = d[["B_hat", "n_hat", "kappa_hat"]].values
    d["condition_id"], d["err"] = c.condition_id.values, flow_err(th, c)
    three = pd.read_csv(OUT / "per_case.csv")
    three = three[three.method == "MAP, solver"].set_index("condition_id").loc[d.condition_id]
    d["err_three_starts"] = three.err.values
    d["max_abs_diff_theta"] = np.abs(th - three[["B_hat", "n_hat", "kappa_hat"]].values).max(1)
    d.to_csv(OUT / "onestart.csv", index=False)
    print(f"one start: median {d.calls.median():.0f} solver calls, median err {d.err.median():.4f} "
          f"(three starts {d.err_three_starts.median():.4f}); same estimate (|dtheta| < 1e-3) on "
          f"{(d.max_abs_diff_theta < 1e-3).sum()} of {len(d)} profiles", flush=True)


def summary():
    per = pd.read_csv(OUT / "per_case.csv")
    tim = pd.read_csv(OUT / "timing.csv").set_index("method")
    gen = json.load(open(OUT / "generation_log.json"))
    sub = per[per.condition_id.isin(per[per.method == "MAP, solver"].condition_id)]
    rows = []
    for (meth), g in per.groupby("method"):
        for label, q in (("all test", g), ("solver subset", sub[sub.method == meth])):
            if q.empty:
                continue
            e = q.err.values
            rows.append(dict(method=meth, subset=label, n=len(e), median=np.median(e), rms=np.sqrt(np.mean(e ** 2)),
                             share_gt_10pct=np.mean(e > 0.1), ms_per_profile=tim.loc[meth, "ms_per_profile"],
                             solver_calls=tim.loc[meth, "solver_calls_per_profile"]))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(s.round(4).to_string())
    print(json.dumps(gen, indent=1))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["emulator", "data", "fit", "onestart", "summary"])
    a = ap.parse_args(argv)
    {"emulator": emulator, "data": data, "fit": run_fits, "onestart": onestart, "summary": summary}[a.part]()


if __name__ == "__main__":
    main()
