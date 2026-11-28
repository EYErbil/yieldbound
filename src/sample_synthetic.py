"""Generate the analytical (cheap, idealized) synthetic dataset.

python -m src.sample_synthetic --config configs/mve.yaml

Outputs in data/synthetic/<name>/:
  conditions.csv            one row per independent base condition (labels + regime flags)
  dense_profiles.npz        clean 101-point profiles (evaluation only)
  sensor_observations.npz   clean + noisy sparse observations per (m, noise, replicate)
  manifest.json             config hash, generator source hash, counts, rejections
These are SYNTHETIC data. They are never experimental observations.
"""
import argparse
import json
import time

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config, source_hash
from src.models import get_spec
from src.sensor_sampling import observe, sensor_positions
from src.splits import assert_group_disjoint, assign_splits


def _draw(spec, rng, size):
    if spec["dist"] == "uniform":
        return rng.uniform(spec["low"], spec["high"], size)
    if spec["dist"] == "loguniform":
        return np.exp(rng.uniform(np.log(spec["low"]), np.log(spec["high"]), size))
    raise ValueError(spec["dist"])


def sample_conditions(cfg):
    """Draw independent (tau_y, K, n, beta) with laminar-regime rejection."""
    rng = derive_rng(cfg["seed"], "conditions")
    R = cfg["geometry"]["R"]
    rho = cfg["fluid"]["rho"]
    n_total = sum(cfg["counts"].values())
    rows, n_rejected, n_rej_u, n_drawn = [], 0, 0, 0
    while len(rows) < n_total:
        batch = 4 * (n_total - len(rows))
        n_drawn += batch
        ty = _draw(cfg["prior"]["tau_y"], rng, batch)
        K = _draw(cfg["prior"]["K"], rng, batch)
        n = _draw(cfg["prior"]["n"], rng, batch)
        beta = _draw(cfg["prior"]["beta"], rng, batch)
        phi = _draw(cfg["prior"]["phi"], rng, batch) if "phi" in cfg["prior"] else np.zeros(batch)
        tw = ty / beta
        G = ph.pressure_gradient_from_wall_stress(tw, R)
        uc_ns = ph.hb_velocity(0.0, ty, K, n, R, G)
        U = ph.hb_bulk_velocity(ty, K, n, R, G) + phi * uc_ns  # uniform slip adds phi*uc_ns to the bulk velocity
        Re = ph.reynolds_metzner_reed(U, tw, rho)
        uc = uc_ns * (1.0 + phi)  # total centreline velocity incl. slip
        lo, hi = cfg["fluid"]["u_center_range"]
        ok_re = Re <= cfg["fluid"]["Re_MR_max"]
        ok_u = (uc >= lo) & (uc <= hi)
        ok = ok_re & ok_u
        n_rejected += int((~ok_re).sum())
        n_rej_u += int((ok_re & ~ok_u).sum())
        for i in np.flatnonzero(ok):
            if len(rows) == n_total:
                n_drawn -= 1  # unused draws are not counted
                continue
            rows.append(dict(tau_y=ty[i], K=K[i], n=n[i], phi=phi[i], tau_w=tw[i], G=G[i], R=R, U_bulk=U[i], Re_MR=Re[i]))
    df = pd.DataFrame(rows)
    df.insert(0, "condition_id", [f"syn{cfg['name']}_{i:05d}" for i in range(len(df))])
    df.insert(1, "material_id", df["condition_id"])  # each synthetic draw is its own independent material state
    df["beta"], _, df["kappa"] = ph.theta_from_physical(df.tau_y.values, df.K.values, df.n.values, df.tau_w.values)
    df["u_center_noslip"] = ph.hb_velocity(0.0, df.tau_y.values, df.K.values, df.n.values, R, df.G.values)
    df["u_slip"] = df.phi * df.u_center_noslip
    df["u_center"] = df.u_center_noslip + df.u_slip
    df["Re_gen"] = ph.reynolds_generalized_madlener(df.U_bulk.values, df.tau_y.values, df.K.values, df.n.values, 2 * R, rho)
    df["split"] = assign_splits(len(df), cfg["counts"], derive_rng(cfg["seed"], "split"))
    df["source"] = "synthetic_analytical"
    df["reference_label_type"] = "generator_truth"
    return df, dict(n_drawn=int(n_drawn), n_rejected_Re=n_rejected, n_rejected_u_center=n_rej_u)


def _finish(df, cfg, R, rho):
    """Derived columns shared by both samplers."""
    df["beta"], _, df["kappa"] = ph.theta_from_physical(df.tau_y.values, df.K.values, df.n.values, df.tau_w.values)
    df["u_center_noslip"] = ph.hb_velocity(0.0, df.tau_y.values, df.K.values, df.n.values, R, df.G.values)
    df["u_slip"] = df.phi * df.u_center_noslip
    df["u_center"] = df.u_center_noslip + df.u_slip
    df["Re_gen"] = ph.reynolds_generalized_madlener(df.U_bulk.values, df.tau_y.values, df.K.values, df.n.values, 2 * R, rho)
    df["source"] = "synthetic_analytical"
    df["reference_label_type"] = "generator_truth"
    return df


def sample_tuples(cfg):
    """Tuple design: independent HB tuples (tau_y, K, n), each run at k pressure conditions.

    A tuple is kept only if k admissible conditions are found within 50 tries; all its conditions share one
    material_id and therefore one split (60/20/20 by tuple).
    """
    rng = derive_rng(cfg["seed"], "tuples")
    R, rho, k = cfg["geometry"]["R"], cfg["fluid"]["rho"], cfg["conditions_per_tuple"]
    lo, hi = cfg["fluid"]["u_center_range"]
    n_tuples = sum(cfg["counts"].values())
    rows, n_tuple_rejected, n_tried = [], 0, 0
    while len(rows) < n_tuples * k:
        ty = _draw(cfg["prior"]["tau_y"], rng, 1)[0]
        K = _draw(cfg["prior"]["K"], rng, 1)[0]
        n = _draw(cfg["prior"]["n"], rng, 1)[0]
        acc = []
        for _ in range(50):
            n_tried += 1
            beta = _draw(cfg["prior"]["beta"], rng, 1)[0]
            tw = ty / beta
            G = float(ph.pressure_gradient_from_wall_stress(tw, R))
            U = float(ph.hb_bulk_velocity(ty, K, n, R, G))
            Re = float(ph.reynolds_metzner_reed(U, tw, rho))
            uc = float(ph.hb_velocity(0.0, ty, K, n, R, G))
            if Re <= cfg["fluid"]["Re_MR_max"] and lo <= uc <= hi:
                acc.append(dict(tau_y=ty, K=K, n=n, phi=0.0, tau_w=tw, G=G, R=R, U_bulk=U, Re_MR=Re))
            if len(acc) == k:
                break
        if len(acc) < k:
            n_tuple_rejected += 1
            continue
        t = len(rows) // k
        for j, a in enumerate(acc):
            a.update(condition_id=f"syn{cfg['name']}_{t:05d}_{j}", material_id=f"syn{cfg['name']}_{t:05d}")
            rows.append(a)
    df = pd.DataFrame(rows)
    mats = df.material_id.unique()
    lab = dict(zip(mats, assign_splits(len(mats), cfg["counts"], derive_rng(cfg["seed"], "split"))))
    df["split"] = df.material_id.map(lab)
    df = _finish(df, cfg, R, rho)
    cols = ["condition_id", "material_id"] + [c for c in df.columns if c not in ("condition_id", "material_id")]
    return df[cols], dict(n_condition_tries=n_tried, n_tuples_rejected=n_tuple_rejected, conditions_per_tuple=k)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    t0 = time.perf_counter()
    out = ROOT / "data" / "synthetic" / cfg["name"]
    out.mkdir(parents=True, exist_ok=True)

    conds, rej = sample_tuples(cfg) if cfg.get("conditions_per_tuple") else sample_conditions(cfg)
    assert_group_disjoint(conds, "material_id")
    model = cfg.get("model", "noslip")
    xd = np.linspace(0, 1, cfg["dense_points"])
    dense = get_spec(model)["fn"](xd, conds[list(get_spec(model)["names"])].values)[0] * conds.R.values[:, None]

    obs = {}
    obs_index = []
    for m in cfg["sensors"]["m"]:
        x = sensor_positions(m, cfg["sensors"]["layout"], cfg["sensors"]["x_max"])
        obs[f"x_m{m}"] = x
        for nl in cfg["noise"]["levels"]:
            for split, nrep in cfg["noise"]["replicates"].items():
                sub = conds[conds.split == split]
                for rep in range(nrep):
                    clean, noisy = observe(sub, x, nl, cfg["seed"], replicate=rep, model=model,
                                           scale_col=cfg["noise"].get("scale", "u_center"))
                    key = f"m{m}_noise{nl:g}_{split}_rep{rep}"
                    obs[key + "_clean"] = clean
                    obs[key + "_noisy"] = noisy
                    obs[key + "_ids"] = sub.condition_id.to_numpy(dtype=str).astype("U32")
                    obs_index.append(dict(key=key, m=m, noise=nl, split=split, replicate=rep, n=len(sub)))
    gen_time = time.perf_counter() - t0

    conds.to_csv(out / "conditions.csv", index=False)
    np.savez_compressed(out / "dense_profiles.npz", x=xd, u=dense, ids=conds.condition_id.to_numpy(dtype=str).astype("U32"))
    np.savez_compressed(out / "sensor_observations.npz", **obs)
    manifest = dict(
        config=cfg["_path"], config_hash=cfg["_hash"], model=model,
        generator_source_hash=source_hash([ROOT / "src" / f for f in
                                           ("physics.py", "models.py", "sample_synthetic.py", "sensor_sampling.py", "splits.py")]),
        units=dict(r="m", u="m/s", tau="Pa", K="Pa s^n", G="Pa/m"),
        counts=conds.split.value_counts().to_dict(), rejections=rej,
        observation_sets=obs_index, generation_wall_time_s=gen_time,
        note=f"SYNTHETIC analytical data (exact laminar HB, {model} generator). Not experimental observations.",
        accepted_ranges={c: [float(conds[c].min()), float(conds[c].max())]
                         for c in ("tau_y", "K", "n", "phi", "tau_w", "beta", "kappa", "u_center", "Re_MR")},
        post_filter_param_corr=conds[["tau_y", "K", "n", "beta"]].corr().round(4).to_dict(),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("counts", "rejections", "generation_wall_time_s")}, indent=1))


if __name__ == "__main__":
    main()
