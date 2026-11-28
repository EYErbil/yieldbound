"""Dimensional-consistency checks for the forward model.

Strategy: rescale the unit system (length by a, time by b, mass by c) and check
that every computed quantity transforms with its declared dimensions.
  tau [Pa = kg m^-1 s^-2] -> c/(a b^2);  K [Pa s^n] -> c/(a b^2) * b^n
  G [Pa/m] -> c/(a^2 b^2);  u [m/s] -> a/b;  gamma_dot [1/s] -> 1/b
"""
import numpy as np

from src import physics as ph


def test_dimensional_homogeneity():
    ty, K, n, R, G = 1.5, 1.3, 0.47, 7.5e-3, 1990.0
    r = np.linspace(0, R, 13)
    u = ph.hb_velocity(r, ty, K, n, R, G)
    gd = ph.hb_shear_rate(r, ty, K, n, R, G)
    U = ph.hb_bulk_velocity(ty, K, n, R, G)
    for a, b, c in [(10.0, 1.0, 1.0), (1.0, 3.0, 1.0), (1.0, 1.0, 7.0), (0.01, 0.2, 5.0)]:
        stress = c / (a * b ** 2)
        u2 = ph.hb_velocity(r * a, ty * stress, K * stress * b ** n, n, R * a, G * c / (a ** 2 * b ** 2))
        gd2 = ph.hb_shear_rate(r * a, ty * stress, K * stress * b ** n, n, R * a, G * c / (a ** 2 * b ** 2))
        U2 = ph.hb_bulk_velocity(ty * stress, K * stress * b ** n, n, R * a, G * c / (a ** 2 * b ** 2))
        np.testing.assert_allclose(u2, u * a / b, rtol=1e-12, atol=1e-18)
        np.testing.assert_allclose(gd2, gd / b, rtol=1e-12, atol=1e-18)
        np.testing.assert_allclose(U2, U * a / b, rtol=1e-12)


def test_input_validation():
    import pytest_compat as pc

    pc.raises(ValueError, ph.hb_velocity, 0.0, -1.0, 1.0, 0.5, 0.01, 100.0)
    pc.raises(ValueError, ph.hb_velocity, 0.0, 1.0, 0.0, 0.5, 0.01, 100.0)
    pc.raises(ValueError, ph.hb_velocity, 0.0, 1.0, 1.0, -0.5, 0.01, 100.0)
    pc.raises(ValueError, ph.hb_velocity, 0.02, 1.0, 1.0, 0.5, 0.01, 100.0)  # r > R
    pc.raises(ValueError, ph.wall_stress, -5.0, 0.01)
