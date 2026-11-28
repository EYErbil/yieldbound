"""Synthetic pretraining of the MLP, with optional physics-guided loss.

python -m src.train_synthetic --config configs/mve.yaml --physics-weight 0
python -m src.train_synthetic --config configs/mve.yaml --physics-weight 0.1
python -m src.train_synthetic --config configs/mve.yaml --all     # every lambda x training seed

Matched comparison: identical architecture, features, output transform, data, splits,
optimizer, batch order (same seed -> same init and same minibatch sequence for every
lambda), epoch budget and early-stopping rule. Early stopping and lambda selection use
VALIDATION L_param only; the test split is never touched here except for the final
saved predictions.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.data import load_observations
from src.fit_nls import box_arrays
from src.mlp import MLP, Adam, Standardizer, features, features_bulk, loss_and_grad_theta
from src.models import theta_columns


def make_features(obs, cfg=None, u=None):
    """Network inputs for a set of observations.

    default ("observed_max"): default features (observed shape + log magnitude).
    "bulk": bulk-velocity inputs {r_i/R, u_i/U} + ln U, ln R, ln G, rho; physics-loss scale U/R.
    """
    u = obs.u_noisy if u is None else u
    mode = (cfg or {}).get("mlp", {}).get("features", "observed_max")
    if mode == "bulk":
        c = obs.conds
        return features_bulk(obs.x, u, c.R.values, c.U_bulk.values, c.G.values, cfg["fluid"]["rho"])
    return features(obs.x, u, obs.conds.R.values)


def _arrays(obs, model="noslip", cfg=None):
    X, v, a = make_features(obs, cfg)
    th = obs.conds[theta_columns(model)].values.astype(float)
    return X, v, a, th


def _subset(obs, materials):
    """Keep only observations of the given material_ids (learning-curve budgets)."""
    keep = obs.conds.material_id.isin(materials).values
    obs.conds = obs.conds[keep].reset_index(drop=True)
    obs.u_noisy, obs.u_clean = obs.u_noisy[keep], obs.u_clean[keep]
    return obs


def train_one(cfg, lam, seed, m=None, noise=None, verbose=False, hidden=None, train_materials=None, tr=None, va=None):
    """Train one network. hidden overrides cfg["mlp"]["hidden"]; train_materials restricts training to a
    subset of material_ids (validation set unchanged). tr / va: ObsSets to use instead of the config's stored
    splits (src/generalization.py: simulation-budget and wide-prior networks)."""
    mc = cfg["mlp"]
    model = cfg.get("model", "noslip")
    lo, hi = box_arrays(cfg["theta_box"], model)
    tr = load_observations(cfg, "train", m, noise) if tr is None else tr
    if train_materials is not None:
        tr = _subset(tr, train_materials)
    va = load_observations(cfg, "val", m, noise) if va is None else va
    Xtr, vtr, atr, thtr = _arrays(tr, model, cfg)
    Xva, vva, ava, thva = _arrays(va, model, cfg)
    std = Standardizer(Xtr)  # train-only scaling
    Xtr_s, Xva_s = std(Xtr), std(Xva)
    th_sd = thtr.std(0)  # train-only target scale
    x = tr.x

    rng_init = derive_rng(cfg["seed"], "mlp_init", seed)
    rng_batch = derive_rng(cfg["seed"], "mlp_batches", seed)
    net = MLP(Xtr.shape[1], hidden or mc["hidden"], lo, hi, rng_init)
    opt = Adam(net.params(), lr=mc["lr"], weight_decay=mc["weight_decay"])
    B = mc["batch_size"]
    best, best_state, best_epoch, wait = np.inf, net.get_state(), 0, 0
    hist = []
    t0 = time.perf_counter()
    for epoch in range(mc["max_epochs"]):
        perm = rng_batch.permutation(len(Xtr_s))
        for s in range(0, len(perm), B):
            idx = perm[s:s + B]
            th_hat, cache = net.forward(Xtr_s[idx])
            _, _, _, g = loss_and_grad_theta(th_hat, thtr[idx], th_sd, x, vtr[idx], atr[idx], lam, model)
            gW, gb = net.backward(g, cache)
            grads = gW + gb
            clip = mc.get("clip_grad_norm")  # optional (default off = all logged results)
            if clip:
                gn = np.sqrt(sum(float(np.sum(gg * gg)) for gg in grads))
                if gn > clip:
                    grads = [gg * (clip / gn) for gg in grads]
            opt.step(net.params(), grads)
        th_va, _ = net.forward(Xva_s)
        _, vLp, vLph, _ = loss_and_grad_theta(th_va, thva, th_sd, x, vva, ava, 1.0, model)
        hist.append(dict(epoch=epoch, val_L_param=vLp, val_L_phys=vLph))
        if vLp < best - 1e-7:
            best, best_state, best_epoch, wait = vLp, net.get_state(), epoch, 0
        else:
            wait += 1
            if wait >= mc["patience"]:
                break
        if verbose and epoch % 200 == 0:
            print(f"  lam={lam} seed={seed} ep={epoch} val_L_param={vLp:.4f} val_L_phys={vLph:.4g}")
    train_time = time.perf_counter() - t0
    net.set_state(best_state)
    return net, std, th_sd, dict(lam=lam, seed=seed, best_epoch=best_epoch, epochs_run=epoch + 1,
                                 val_L_param=float(best), train_time_s=train_time), pd.DataFrame(hist)


def predict(net, std, obs, n_timing=100, cfg=None):
    X, _, _ = make_features(obs, cfg)
    Xs = std(X)
    t0 = time.perf_counter()
    th, _ = net.forward(Xs)
    batched_ms = 1e3 * (time.perf_counter() - t0) / len(X)
    single = []
    if (cfg or {}).get("mlp", {}).get("features") == "bulk":
        n_timing = 0  # latency is timed in the benchmark runs only
    for i in range(min(n_timing, len(X))):  # single-profile latency incl. feature computation
        t0 = time.perf_counter()
        f, _, _ = features(obs.x, obs.u_noisy[i:i + 1], obs.conds.R.values[i:i + 1])
        net.forward(std(f))
        single.append(1e3 * (time.perf_counter() - t0))
    return th, (float(np.median(single)) if single else float("nan")), batched_ms


def save_checkpoint(path, net, std, th_sd, meta):
    arrs = {f"p{i}": p for i, p in enumerate(net.params())}
    np.savez(path, **arrs, std_mu=std.mu, std_sd=std.sd, th_sd=th_sd, lo=net.lo, hi=net.hi,
             meta=json.dumps(meta))


def run(cfg, lams, seeds, m=None, noise=None, out_name=None, verbose=True):
    out = ROOT / "results" / (out_name or cfg["name"])
    ck = ROOT / "checkpoints" / (out_name or cfg["name"])
    out.mkdir(parents=True, exist_ok=True)
    ck.mkdir(parents=True, exist_ok=True)
    rows, metas = [], []
    for lam in lams:
        for seed in seeds:
            net, std, th_sd, meta, hist = train_one(cfg, lam, seed, m, noise, verbose=False)
            mm = meta.copy()
            tag = f"lam{lam:g}_seed{seed}"
            for split in ("val", "test"):
                obs = load_observations(cfg, split, m, noise)
                th, lat1, latb = predict(net, std, obs)
                ty, K, n = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], obs.conds.tau_w.values)
                df = pd.DataFrame(dict(condition_id=obs.conds.condition_id, material_id=obs.conds.material_id,
                                       method="MLP (L_param)" if lam == 0 else "MLP (L_param + λ L_phys)",
                                       lam=lam, seed=seed, m=obs.m, noise=obs.noise, replicate=0, split=split,
                                       beta_hat=th[:, 0], n_hat=n, kappa_hat=th[:, 2],
                                       phi_hat=th[:, 3] if th.shape[1] > 3 else 0.0, tau_y_hat=ty, K_hat=K,
                                       model=cfg.get("model", "noslip"),
                                       evaluation_latency_ms=lat1, batched_latency_ms=latb))
                rows.append(df)
            mm.update(m=obs.m, noise=obs.noise)
            metas.append(mm)
            hist.to_csv(out / f"history_{tag}.csv", index=False)
            save_checkpoint(ck / f"mlp_{tag}.npz", net, std, th_sd, mm)
            if verbose:
                print(f"lam={lam:g} seed={seed}: val_L_param={meta['val_L_param']:.4f} best_epoch={meta['best_epoch']} "
                      f"time={meta['train_time_s']:.1f}s")
    preds = pd.concat(rows, ignore_index=True)
    return preds, pd.DataFrame(metas)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--physics-weight", type=float, default=None)
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    lams = cfg["mlp"]["lambdas"] if args.all or args.physics_weight is None else [args.physics_weight]
    preds, metas = run(cfg, lams, cfg["training_seeds"])
    out = ROOT / "results" / cfg["name"]
    suffix = "all" if len(lams) > 1 else f"lam{lams[0]:g}"
    preds.to_csv(out / f"mlp_predictions_{suffix}.csv", index=False)
    metas.to_csv(out / f"mlp_training_{suffix}.csv", index=False)


if __name__ == "__main__":
    main()
