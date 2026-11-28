"""Dense profiles: does the network catch up with the fits when it is given more simulations?

python -m src.dense_budget [--workers 3]

With 96 measured velocities and 1 % noise the fits are limited only by the noise, and a network trained on 2500
simulations is limited by how well it has learned the map (src.run_grid, configs/conf_dense_*.yaml). Here networks
with the paper's architecture, loss (physics weight 1) and training procedure are trained on 2500, 10,000 and 25,000
fresh simulations observed at 96 points, three initializations each, outputs averaged, and scored on the test profiles
of the dense grid (same conditions and noise draws as the fits there).

Outputs: results/dense_budget/summary.csv and per_case.csv.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import ROOT, derive_rng, load_config  # noqa: E402
from src.data import ObsSet, load_observations  # noqa: E402
from src.generalization import draw_conditions, flow_err, summarize  # noqa: E402
from src.mlp import features  # noqa: E402
from src.sensor_sampling import observe  # noqa: E402
from src.train_synthetic import train_one  # noqa: E402

OUT = ROOT / "results" / "dense_budget"
M, NOISE = 96, 0.01
SIZES = [2500, 10000, 25000]
SEEDS = [0, 1, 2]
GENERATORS = ("noslip", "slip")


def _train(job):
    gen, N, seed = job
    cfg = load_config(f"configs/conf_dense_{gen}.yaml")
    x = np.arange(M) / (M - 1)
    conds = draw_conditions(cfg, max(SIZES), derive_rng(cfg["seed"], "dense_budget_pool"), f"dense{gen}")
    clean, noisy = observe(conds, x, NOISE, cfg["seed"], tag="dense_budget_obs", model=cfg.get("model", "noslip"))
    tr = ObsSet(conds=conds.iloc[:N].reset_index(drop=True), x=x, u_noisy=noisy[:N], u_clean=clean[:N], m=M, noise=NOISE)
    va = load_observations(cfg, "val", M, NOISE)
    te = load_observations(cfg, "test", M, NOISE)
    net, std, _, meta, _ = train_one(cfg, 1.0, seed, tr=tr, va=va)
    X, _, _ = features(te.x, te.u_noisy, te.conds.R.values)
    return dict(generator=gen, N=N, seed=seed, theta=net.forward(std(X))[0], epochs=meta["epochs_run"],
                train_time_s=meta["train_time_s"])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(g, N, s) for N in SIZES[::-1] for g in GENERATORS for s in SEEDS]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_train, jobs))
    rows, summ = [], []
    for gen in GENERATORS:
        cfg = load_config(f"configs/conf_dense_{gen}.yaml")
        te = load_observations(cfg, "test", M, NOISE)
        grid = pd.read_csv(ROOT / "results" / f"conf_dense_{gen}" / "grid_summary.csv")
        grid = grid[(grid.m == M) & np.isclose(grid.noise, NOISE)].set_index("method").err_flowcurve_logrms_median
        for N in SIZES:
            r = [q for q in res if q["generator"] == gen and q["N"] == N]
            e = flow_err(np.mean([q["theta"] for q in r], axis=0), te.conds)
            rows.append(pd.DataFrame(dict(generator=gen, N=N, condition_id=te.conds.condition_id, err=e)))
            s = summarize(e)
            s.update(generator=gen, N=N, ls_median=float(grid["NLS"]), map_median=float(grid["MAP-NLS"]),
                     train_time_s=float(np.sum([q["train_time_s"] for q in r])))
            summ.append(s)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)
    s = pd.DataFrame(summ)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
