"""Loading saved synthetic observations into aligned arrays."""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import ROOT


@dataclass
class ObsSet:
    conds: pd.DataFrame  # rows aligned with u_noisy / u_clean
    x: np.ndarray
    u_noisy: np.ndarray
    u_clean: np.ndarray
    m: int
    noise: float


def load_observations(cfg, split, m=None, noise=None, replicate=0):
    d = ROOT / "data" / "synthetic" / cfg["name"]
    conds = pd.read_csv(d / "conditions.csv")
    obs = np.load(d / "sensor_observations.npz")
    m = cfg["sensors"]["m"][0] if m is None else m
    noise = cfg["noise"]["levels"][0] if noise is None else noise
    key = f"m{m}_noise{noise:g}_{split}_rep{replicate}"
    ids = obs[key + "_ids"]
    sub = conds.set_index("condition_id").loc[ids].reset_index()
    assert (sub.split == split).all(), "split mismatch: leakage guard"
    return ObsSet(conds=sub, x=obs[f"x_m{m}"], u_noisy=obs[key + "_noisy"], u_clean=obs[key + "_clean"], m=m, noise=noise)


def load_dense(cfg):
    d = ROOT / "data" / "synthetic" / cfg["name"]
    z = np.load(d / "dense_profiles.npz")
    return z["x"], pd.DataFrame(z["u"], index=z["ids"])
