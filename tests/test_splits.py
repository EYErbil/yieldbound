import numpy as np
import pandas as pd

from src.splits import assert_group_disjoint, assign_splits
from tests.pytest_compat import raises


def test_assign_splits_counts():
    lab = assign_splits(10, {"train": 6, "val": 2, "test": 2}, np.random.default_rng(0))
    assert (lab == "train").sum() == 6 and (lab == "test").sum() == 2


def test_group_disjoint_detects_material_leakage():
    ok = pd.DataFrame(dict(material_id=["A", "A", "B"], split=["train", "train", "test"]))
    assert assert_group_disjoint(ok, "material_id")
    bad = pd.DataFrame(dict(material_id=["A", "A", "B"], split=["train", "test", "test"]))
    raises(AssertionError, assert_group_disjoint, bad, "material_id")
