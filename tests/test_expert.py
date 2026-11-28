"""Gradient method and slip invariance (src/expert_checks.py)."""
import numpy as np

from src.expert_checks import gradient_method
from src.metrics import flow_curve_log_rms
from src.models import v_slip


def _profile(x, beta=0.3, n=0.5, kappa=0.0, phi=0.0, R=0.0075):
    v, _ = v_slip(x, np.array([[beta, n, kappa, phi]]))
    return v[0] * R


def test_gradient_method_recovers_flow_curve_on_dense_exact_profile():
    R, tw = 0.0075, 4.0
    beta, n, kappa = 0.3, 0.5, 0.0
    x = np.linspace(0, 1, 60)
    est, pts = gradient_method(x, _profile(x, beta, n, kappa, R=R), R, tw, noise_rel=0.0)
    ty, K = beta * tw, tw * np.exp(kappa)
    assert pts["keep"].sum() >= 3
    assert flow_curve_log_rms(*est, ty, K, n, tw)[0] < 0.02


def test_gradient_method_ignores_uniform_slip():
    R, tw = 0.0075, 4.0
    x = np.arange(8) / 7
    u = _profile(x, R=R)
    a, _ = gradient_method(x, u, R, tw, noise_rel=0.0)
    b, _ = gradient_method(x, u + 0.3 * u[0], R, tw, noise_rel=0.0)
    assert np.allclose(a, b)
