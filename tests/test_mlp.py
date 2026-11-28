"""Gradient checks for the hand-written MLP + physics loss."""
import numpy as np

from src import physics as ph
from src.mlp import MLP, features, loss_and_grad_theta
from src.sensor_sampling import sensor_positions

LO = np.array([0.0, 0.2, -7.0])
HI = np.array([0.95, 1.2, 3.0])


def _batch(rng, B=6, m=8):
    x = sensor_positions(m)
    th = np.column_stack([rng.uniform(0.1, 0.8, B), rng.uniform(0.35, 0.7, B), rng.uniform(-3.5, -0.5, B)])
    R = np.full(B, 7.5e-3)
    u = ph.hb_velocity_theta(x[None, :], th[:, :1], th[:, 1:2], th[:, 2:], R=R[:, None])
    u = u * (1 + 0.01 * rng.standard_normal(u.shape))
    X, v, a = features(x, u, R)
    return x, th, X, v, a


def _total_loss(net, X, th, sd, x, v, a, lam):
    th_hat, _ = net.forward(X)
    return loss_and_grad_theta(th_hat, th, sd, x, v, a, lam)[0]


def test_mlp_gradients_match_finite_differences():
    rng = np.random.default_rng(3)
    x, th, X, v, a = _batch(rng)
    sd = np.array([0.2, 0.1, 0.8])
    for lam in (0.0, 1.0):
        net = MLP(X.shape[1], [16, 16], LO, HI, np.random.default_rng(0))
        th_hat, cache = net.forward(X)
        _, _, _, dth = loss_and_grad_theta(th_hat, th, sd, x, v, a, lam)
        gW, gb = net.backward(dth, cache)
        grads = gW + gb
        for p, g in zip(net.params(), grads):
            idx = [tuple(rng.integers(0, s) for s in p.shape) for _ in range(5)]
            for ix in idx:
                old = p[ix]
                h = 1e-6
                p[ix] = old + h
                lp = _total_loss(net, X, th, sd, x, v, a, lam)
                p[ix] = old - h
                lm = _total_loss(net, X, th, sd, x, v, a, lam)
                p[ix] = old
                fd = (lp - lm) / (2 * h)
                assert abs(fd - g[ix]) <= 1e-5 * max(1.0, abs(fd)), (lam, ix, fd, g[ix])


def test_features_use_observed_data_only():
    import inspect

    assert list(inspect.signature(features).parameters) == ["x", "u_obs", "R"]


def test_lambda_zero_is_pure_supervised():
    rng = np.random.default_rng(5)
    x, th, X, v, a = _batch(rng)
    sd = np.ones(3)
    th_hat = th + 0.1
    L, Lp, Lph, g = loss_and_grad_theta(th_hat, th, sd, x, v, a, 0.0)
    assert Lph == 0.0 and np.isclose(L, Lp)
