"""NLS baseline sanity: exact recovery from noiseless data when identifiable."""
import numpy as np

from src import physics as ph
from src.fit_nls import box_arrays, fit_profile
from src.sensor_sampling import sensor_positions

BOX = {"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0]}


def test_noiseless_recovery_m12():
    lo, hi = box_arrays(BOX)
    x = sensor_positions(12)
    R = 7.5e-3
    rng = np.random.default_rng(1)
    for beta, n, kappa in [(0.3, 0.5, -1.5), (0.6, 0.4, -2.5), (0.15, 0.65, -0.8)]:
        u = ph.hb_velocity_theta(x, beta, n, kappa, R=R)
        r = fit_profile(x, u, R, lo, hi, n_starts=3, rng=rng)
        np.testing.assert_allclose(r["theta"], [beta, n, kappa], atol=2e-4)
        assert r["cost"] < 1e-12


def test_nls_uses_no_labels_signature():
    # fit_profile receives only geometry, sensor radii and observed velocities.
    import inspect

    params = list(inspect.signature(fit_profile).parameters)
    assert params[:5] == ["x", "u_obs", "R", "lo", "hi"]
    assert not any(p in params for p in ("tau_y", "K", "beta_true", "u_clean", "u_center"))


def test_map_prior_pulls_toward_mean_and_vanishes_with_weak_prior():
    lo, hi = box_arrays(BOX)
    x = sensor_positions(8)
    R = 7.5e-3
    th = np.array([0.3, 0.5, -1.5])
    u = ph.hb_velocity_theta(x, *th, R=R)
    mu = np.array([0.5, 0.6, -1.0])
    strong = fit_profile(x, u, R, lo, hi, rng=np.random.default_rng(0),
                         prior=dict(mu=mu, sd=np.array([1e-5, 1e-5, 1e-5]), noise_rel=0.01))
    weak = fit_profile(x, u, R, lo, hi, rng=np.random.default_rng(0),
                       prior=dict(mu=mu, sd=np.array([1e3, 1e3, 1e3]), noise_rel=0.01))
    assert np.max(np.abs(strong["theta"] - mu)) < 0.05          # strong prior dominates
    np.testing.assert_allclose(weak["theta"], th, atol=1e-3)      # weak prior -> plain least squares
