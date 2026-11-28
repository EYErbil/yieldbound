"""Leakage guards on the saved synthetic dataset (run after src.sample_synthetic)."""
import pathlib

import numpy as np
import pandas as pd

from src.config import load_config

ROOT = pathlib.Path(__file__).resolve().parents[1]
D = ROOT / "data" / "synthetic" / "mve"


def _have_data():
    return (D / "conditions.csv").exists()


def test_conditions_unique_and_split_disjoint():
    if not _have_data():
        return
    c = pd.read_csv(D / "conditions.csv")
    assert c.condition_id.is_unique and c.material_id.is_unique
    assert c.groupby("material_id").split.nunique().max() == 1
    cfg = load_config("configs/mve.yaml")
    assert c.split.value_counts().to_dict() == cfg["counts"]


def test_observation_ids_stay_in_their_split():
    if not _have_data():
        return
    c = pd.read_csv(D / "conditions.csv").set_index("condition_id")
    z = np.load(D / "sensor_observations.npz")
    seen = {}
    for k in z.files:
        if k.endswith("_ids"):
            split = k.split("_")[2]
            ids = z[k]
            assert (c.loc[ids, "split"] == split).all()
            for i in ids:
                seen.setdefault(i, set()).add(split)
    assert all(len(s) == 1 for s in seen.values())


def test_no_parameter_duplicates_across_splits():
    if not _have_data():
        return
    c = pd.read_csv(D / "conditions.csv")
    key = c[["tau_y", "K", "n", "tau_w"]].round(10).astype(str).agg("|".join, axis=1)
    assert key.groupby(key).size().max() == 1


def test_observations_reproducible():
    from src.sensor_sampling import observe, sensor_positions

    if not _have_data():
        return
    c = pd.read_csv(D / "conditions.csv").head(5)
    x = sensor_positions(8)
    _, a = observe(c, x, 0.01, 123)
    _, b = observe(c.iloc[::-1], x, 0.01, 123)
    np.testing.assert_array_equal(a, b[::-1])
