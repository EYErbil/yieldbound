"""Group-aware splitting: split by independent base condition / material BEFORE replicates."""
import numpy as np


def assign_splits(n_total, counts, rng):
    """Return an array of split labels for n_total independent base conditions."""
    if sum(counts.values()) != n_total:
        raise ValueError("counts must sum to n_total")
    labels = np.concatenate([[k] * v for k, v in counts.items()])
    return labels[rng.permutation(n_total)]


def assert_group_disjoint(df, group_col, split_col="split"):
    """Raise if any group (condition or material) appears in more than one split."""
    per_group = df.groupby(group_col)[split_col].nunique()
    bad = per_group[per_group > 1]
    if len(bad):
        raise AssertionError(f"leakage: {len(bad)} {group_col} values span several splits, e.g. {list(bad.index[:5])}")
    return True
