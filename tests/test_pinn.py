"""The PINN baseline: its Jacobian against finite differences, and its limit on a noise-free profile."""
import numpy as np

from src import physics as ph
from src.pinn_baseline import N_COLL, NW, fit_pinn, residuals


def test_pinn_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    xd = np.arange(8) / 7
    xc = (np.arange(N_COLL) + 0.5) / N_COLL
    p = np.r_[rng.normal(0, 0.7, NW), 0.31, 0.55, -0.4]
    vt = rng.uniform(0, 1, 8)
    prior = (np.array([0.4, 0.5, -0.5]), np.array([0.2, 0.1, 1.0]))
    r, J = residuals(p, xd, vt, xc, 3.0, 10.0, prior)
    for k in rng.choice(len(p), 40, replace=False).tolist() + [NW, NW + 1, NW + 2]:
        h = 1e-6 * max(1.0, abs(p[k]))
        dp = np.zeros_like(p)
        dp[k] = h
        fd = (residuals(p + dp, xd, vt, xc, 3.0, 10.0, prior, jac=False)[0]
              - residuals(p - dp, xd, vt, xc, 3.0, 10.0, prior, jac=False)[0]) / (2 * h)
        assert np.allclose(J[:, k], fd, rtol=2e-4, atol=2e-5 * (1 + np.abs(fd).max())), k


def test_pinn_recovers_a_noise_free_profile():
    x = np.arange(8) / 7
    th = np.array([0.35, 0.5, -0.3])
    u = ph.hb_velocity_theta(x, *th, R=0.0075)
    f = fit_pinn(x, u, 0.0075, np.array([0.0, 0.2, -7.0]), np.array([0.95, 1.2, 3.0]), 1000.0, np.random.default_rng(1))
    v_hat = ph.hb_velocity_theta(x, *f["theta"])
    assert np.max(np.abs(v_hat - u / 0.0075)) < 5e-3 * np.max(u / 0.0075)
