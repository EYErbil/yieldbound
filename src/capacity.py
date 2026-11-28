"""Does the size of the network change the answer?

python -m src.capacity [--workers 6]

The paper's networks have two hidden layers of 64 units. A network that is too small could not represent the
posterior mean, and a larger one might, in principle, do better. Here networks with one to three hidden layers of
16 to 256 units are trained with the paper's loss (physics weight 1), optimizer and early stopping, on 2500 and
10,000 simulations (the pools of the simulation-budget study, src.generalization), with three initializations each,
outputs averaged. They are scored on the Table 2 test sets (m = 8, 1 % noise) and against the exact posterior mean
(src.bayes_reference).

Outputs: results/capacity/per_case.csv and summary.csv.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.bayes_agreement import flow_curve_distance  # noqa: E402
from src.config import ROOT, derive_rng, load_config  # noqa: E402
from src.data import load_observations  # noqa: E402
from src.generalization import BUDGETS, NOISE, SEEDS, draw_conditions, flow_err, make_obs, subset, summarize  # noqa: E402
from src.mlp import features  # noqa: E402
from src.train_synthetic import train_one  # noqa: E402

OUT = ROOT / "results" / "capacity"
ARCH = {"1 x 64": [64], "2 x 16": [16, 16], "2 x 64": [64, 64], "2 x 256": [256, 256], "3 x 64": [64, 64, 64]}
SIZES = [2500, 10000]
GENERATORS = ("conf_noslip", "conf_slip")


def _train(job):
    name, arch, N, seed = job
    cfg = load_config(f"configs/{name}.yaml")
    va = load_observations(cfg, "val", 8, NOISE)
    te = load_observations(cfg, "test", 8, NOISE)
    pool = make_obs(cfg, draw_conditions(cfg, max(BUDGETS), derive_rng(cfg["seed"], "budget_pool"), f"bud{name}"),
                    "budget_obs")
    t0 = time.perf_counter()
    net, std, _, meta, _ = train_one(cfg, 1.0, seed, tr=subset(pool, N), va=va, hidden=ARCH[arch])
    X, _, _ = features(te.x, te.u_noisy, te.conds.R.values)
    th = net.forward(std(X))[0]
    n_par = int(sum(p.size for p in net.params()))
    return dict(generator=name, arch=arch, N=N, seed=seed, theta=th, n_params=n_par, epochs=meta["epochs_run"],
                train_time_s=time.perf_counter() - t0)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(g, arch, N, s) for N in SIZES[::-1] for arch in ("2 x 256", "3 x 64", "2 x 64", "1 x 64", "2 x 16")
            for g in GENERATORS for s in SEEDS]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(_train, jobs))
    post = pd.read_csv(ROOT / "results" / "bayes_reference" / "posterior_theta.csv")
    rows, summ = [], []
    for name in GENERATORS:
        cfg = load_config(f"configs/{name}.yaml")
        te = load_observations(cfg, "test", 8, NOISE)
        pm = post[post.generator == name].set_index("condition_id").loc[te.conds.condition_id][
            ["pm_beta", "pm_n", "pm_kappa"]].values
        c = te.conds
        th_true = np.c_[c.beta.values, c.n.values, c.kappa.values]
        cond = pd.read_csv(ROOT / "data" / "synthetic" / name / "conditions.csv")
        sd_tr = cond[cond.split == "train"][["beta", "n", "kappa"]].values.std(0)
        mse_pm = float(np.mean(((pm - th_true) / sd_tr) ** 2))      # the smallest achievable (Bayes risk)
        for arch in ARCH:
            for N in SIZES:
                r = [q for q in res if q["generator"] == name and q["arch"] == arch and q["N"] == N]
                th = np.mean([q["theta"] for q in r], axis=0)
                e = flow_err(th, te.conds)
                dfc = flow_curve_distance(th[:, :3], pm, te.conds)
                rows.append(pd.DataFrame(dict(generator=name, arch=arch, N=N, condition_id=te.conds.condition_id, err=e,
                                              dist_to_postmean=dfc)))
                s = summarize(e)
                s.update(generator=name, arch=arch, N=N, n_params=r[0]["n_params"],
                         param_mse_ratio=float(np.mean(((th[:, :3] - th_true) / sd_tr) ** 2)) / mse_pm,
                         median_dist_to_postmean=float(np.median(dfc)),
                         mean_epochs=float(np.mean([q["epochs"] for q in r])),
                         train_time_s=float(np.sum([q["train_time_s"] for q in r])))
                summ.append(s)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "per_case.csv", index=False)
    s = pd.DataFrame(summ)[["generator", "arch", "N", "n_params", "param_mse_ratio", "median", "rms", "share_gt_10pct",
                            "median_dist_to_postmean", "mean_epochs", "train_time_s", "n"]]
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
