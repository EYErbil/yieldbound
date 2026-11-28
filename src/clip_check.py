"""Remedy for the one physics-loss training failure in the grid. Post-hoc.

python -m src.clip_check

The failed run (conf_grid_slip, m = 12, no noise, lambda = 1, seed 2) is deterministic: in the first epoch the physics-loss
gradients are huge (validation L_phys ~ 1e3), the bounded outputs saturate, and the network never recovers.
Here every seed of that cell, and of two other cells for comparison, is retrained with gradient-norm clipping
(mlp.clip_grad_norm = 1.0) and compared with the original (unclipped) training on the same test profiles.
Output: results/clip_check/clip_check.csv
"""
import copy

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, load_config
from src.data import load_observations
from src.metrics import flow_curve_log_rms
from src.train_synthetic import predict, train_one

CELLS = [("conf_grid_slip", 12, 0.0), ("conf_grid_slip", 8, 0.01), ("conf_grid_noslip", 8, 0.01)]


def main():
    out = ROOT / "results" / "clip_check"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, m, nl in CELLS:
        base = load_config(f"configs/{name}.yaml")
        obs = load_observations(base, "test", m, nl)
        c = obs.conds
        for clip in (None, 1.0):
            cfg = copy.deepcopy(base)
            cfg["mlp"]["clip_grad_norm"] = clip
            for seed in base["training_seeds"]:
                net, std, _, meta, hist = train_one(cfg, 1.0, seed, m, nl)
                th, _, _ = predict(net, std, obs, n_timing=0)
                ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], c.tau_w.values)
                err = flow_curve_log_rms(ty, K, n, c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)
                rows.append(dict(config=name, m=m, noise=nl, clip_grad_norm=clip or 0.0, seed=seed,
                                 val_L_param=meta["val_L_param"], best_epoch=meta["best_epoch"],
                                 test_flowcurve_median=float(np.median(err))))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out / "clip_check.csv", index=False)
    print(df.pivot_table(index=["config", "m", "noise", "seed"], columns="clip_grad_norm",
                         values="test_flowcurve_median").round(4).to_string())


if __name__ == "__main__":
    main()
