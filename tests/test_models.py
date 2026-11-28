"""Slip-aware forward model: Jacobian, limits, NLS recovery, MLP gradient."""
import numpy as np

from src import physics as ph
from src.fit_nls import box_arrays, fit_profile
from src.mlp import MLP, features, loss_and_grad_theta
from src.models import v_noslip, v_slip
from src.sensor_sampling import sensor_positions

BOX = {"beta": [0.0, 0.95], "n": [0.2, 1.2], "kappa": [-7.0, 3.0], "phi": [0.0, 3.0]}


def test_slip_reduces_to_noslip_at_phi_zero():
    x = np.linspace(0, 1, 9)
    th = np.array([[0.3, 0.5, -1.2]])
    a, _ = v_noslip(x, th)
    b, _ = v_slip(x, np.array([[0.3, 0.5, -1.2, 0.0]]))
    np.testing.assert_allclose(a, b, rtol=0, atol=0)


def test_slip_matches_physical_slip_model():
    R, G, ty, K, n, phi = 7.5e-3, 1990.0, 1.475, 1.355, 0.465, 0.4
    tw = G * R / 2
    beta, nn, kappa = ph.theta_from_physical(ty, K, n, tw)
    x = np.linspace(0, 1, 11)
    us = phi * ph.hb_velocity(0.0, ty, K, n, R, G)
    ref = ph.hb_velocity_slip(x * R, ty, K, n, R, G, us)
    v, _ = v_slip(x, np.array([[beta, nn, kappa, phi]]))
    np.testing.assert_allclose(v[0] * R, ref, rtol=1e-12)
    assert v[0, -1] * R > 0  # non-zero wall velocity


def test_slip_jacobian_fd():
    rng = np.random.default_rng(2)
    x = np.linspace(0, 1, 10)
    for _ in range(30):
        th = np.array([rng.uniform(0.07, 0.83), rng.uniform(0.3, 1.0), rng.uniform(-4, 0.5), rng.uniform(0, 2)])
        if np.min(np.abs(x - th[0])) < 2e-3:
            continue
        v, J = v_slip(x, th[None])
        for j in range(4):
            e = np.zeros(4)
            e[j] = 1e-6
            fd = (v_slip(x, (th + e)[None])[0] - v_slip(x, (th - e)[None])[0]) / 2e-6
            assert np.max(np.abs(fd[0] - J[0, :, j])) / np.max(np.abs(v)) < 1e-6


def test_slip_nls_noiseless_recovery():
    lo, hi = box_arrays(BOX, "slip")
    x = sensor_positions(12, x_max=1.0)
    R = 7.5e-3
    for th in [(0.3, 0.5, -1.5, 0.5), (0.5, 0.45, -1.0, 1.2), (0.2, 0.6, -2.0, 0.0)]:
        u = v_slip(x, np.array([th]))[0][0] * R
        r = fit_profile(x, u, R, lo, hi, n_starts=3, rng=np.random.default_rng(0), model="slip")
        np.testing.assert_allclose(r["theta"], th, atol=5e-4)


def test_slip_mlp_physics_gradient_fd():
    rng = np.random.default_rng(4)
    x = sensor_positions(8, x_max=1.0)
    B = 5
    th = np.column_stack([rng.uniform(0.1, 0.8, B), rng.uniform(0.35, 0.7, B), rng.uniform(-3, -0.5, B), rng.uniform(0, 1.5, B)])
    R = np.full(B, 7.5e-3)
    u = v_slip(x, th)[0] * R[:, None]
    X, v, a = features(x, u, R)
    lo, hi = box_arrays(BOX, "slip")
    net = MLP(X.shape[1], [8], lo, hi, np.random.default_rng(1))
    sd = np.ones(4)
    th_hat, cache = net.forward(X)
    _, _, _, g = loss_and_grad_theta(th_hat, th, sd, x, v, a, 1.0, "slip")
    gW, _ = net.backward(g, cache)
    W = net.W[0]
    for ix in [(0, 0), (3, 5), (8, 7)]:
        old = W[ix]
        W[ix] = old + 1e-6
        lp = loss_and_grad_theta(net.forward(X)[0], th, sd, x, v, a, 1.0, "slip")[0]
        W[ix] = old - 1e-6
        lm = loss_and_grad_theta(net.forward(X)[0], th, sd, x, v, a, 1.0, "slip")[0]
        W[ix] = old
        assert abs((lp - lm) / 2e-6 - gW[0][ix]) < 1e-5 * max(1, abs(gW[0][ix]))
