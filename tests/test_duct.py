"""Square-duct solver (src/duct.py): validation against known results."""
import numpy as np

from src.duct import SquareDuct, bingham_stopping_limit, newtonian_series_Q


def test_newtonian_flow_rate_matches_series():
    d = SquareDuct(28)
    q = d.flow_rate(d.solve(0.0, 1.0))
    assert abs(q / newtonian_series_Q() - 1) < 2e-3


def test_power_law_converges_with_mesh():
    x = np.arange(8) / 7
    a = SquareDuct(28).midplane(SquareDuct(28).solve(0.0, 0.5), x)
    d42 = SquareDuct(42)
    b = d42.midplane(d42.solve(0.0, 0.5), x)
    assert np.max(np.abs(a[:7] / b[:7] - 1)) < 5e-3


def test_bingham_stopping_limit():
    d = SquareDuct(28)
    bc = bingham_stopping_limit()
    assert abs(bc - 1.0603) < 1e-3
    q_below = d.flow_rate(d.solve(0.8 * bc, 1.0))
    q_above = d.flow_rate(d.solve(1.1 * bc, 1.0))
    assert q_below > 50 * q_above  # above the limit only the regularization creep remains


def test_field_symmetric_about_diagonal_and_plug_flat():
    d = SquareDuct(28)
    F = d.field(d.solve(0.4, 0.5))
    assert np.max(np.abs(F - F.T)) < 1e-6 * F.max()
    assert abs(F[0, 0] - F[2, 0]) < 1e-3 * F[0, 0]  # unyielded core moves as a plug
