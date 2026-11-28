"""Checks on the digitized second-laboratory data (Peixinho 2004)."""
import numpy as np

from src.ingest_peixinho import PROFILES, load, sample_with_wall


def test_flux_matches_measured_bulk_velocity():
    _, idx, _ = load()
    assert np.all(np.abs(idx.flux_check - 1.0) < 0.03)


def test_caption_consistency_after_correction():
    """Fig 2.2 as printed and Fig 2.3 with the documented U correction reproduce the captions' Hb within 5 %."""
    _, idx, _ = load()
    assert np.all(np.abs(idx.Hb_check / idx.Hb_caption - 1.0) < 0.05)


def test_wall_extrapolation_is_nonnegative_and_small():
    df, idx, _ = load()
    for pid, g in df.groupby("profile_id"):
        u1, ext = sample_with_wall(g, np.array([0.5, 1.0]))
        U = idx.set_index("profile_id").U_used[pid]
        assert ext[1] and not ext[0]
        assert 0.0 <= u1[1] / U < 0.15


def test_profiles_registered():
    df, idx, _ = load()
    assert len(idx) == len(PROFILES) and df.groupby("profile_id").size().min() >= 20
