"""Fixed radial sensor layouts and measurement-noise model (synthetic only)."""
import numpy as np

from src.models import get_spec
from src.config import derive_rng


def sensor_positions(m, layout="uniform", x_max=0.95):
    """Normalized radii x_i = r_i / R for m sensors. Fixed design, never data-dependent."""
    if m < 2:
        raise ValueError("need at least 2 sensors")
    if layout == "uniform":
        return x_max * np.arange(m) / (m - 1)
    if layout == "interior":  # uniformly spaced interior sensors, x_i = (i+1)/(m+1)
        return np.arange(1, m + 1) / (m + 1)
    if layout == "wall_biased":  # cosine clustering toward the wall
        t = np.arange(m) / (m - 1)
        return x_max * np.sin(0.5 * np.pi * t)
    raise ValueError(f"unknown layout {layout}")


def observe(conds, x, noise_level, master_seed, replicate=0, tag="obs", model="noslip", scale_col="u_center"):
    """Clean + noisy sensor velocities for every condition.

    conds: DataFrame with columns condition_id, beta, n, kappa, (phi), R, u_center.
    u_center is the TOTAL clean centreline velocity (including slip for model="slip").
    sigma_i = noise_level * conds[scale_col]: u_center (clean centreline velocity, default) or U_bulk (bulk velocity). Either way a generation-only scale
    that is NEVER passed to inference). The RNG stream is keyed by condition_id, m,
    noise level and replicate, so observations are reproducible and independent of
    row order and of which other conditions exist.
    """
    m = len(x)
    spec = get_spec(model)
    th = conds[list(spec["names"])].values.astype(float)
    clean = spec["fn"](np.asarray(x, dtype=float), th)[0] * conds["R"].values[:, None]
    noisy = np.empty_like(clean)
    for i, cid in enumerate(conds["condition_id"].values):
        rng = derive_rng(master_seed, tag, cid, m, f"{noise_level:.6g}", replicate)
        noisy[i] = clean[i] + rng.normal(0.0, noise_level * conds[scale_col].values[i], size=m)
    return clean, noisy
