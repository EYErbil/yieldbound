"""Shared error metrics.

Flow-curve error over the shear-rate range a pipe flow probes:
  window  = [gd_w / 100, gd_w], gd_w = reference wall shear rate ((tau_w - tau_y)/K)^(1/n)
            (shear rates in a pipe run continuously from 0 at the plug edge to gd_w at the wall;
             the lower bound is a fixed two-decade convention)
  err_fc  = RMS over 50 log-spaced gd in the window of ln( tau_hat(gd) / tau_ref(gd) )
A value of 0.05 means ~5 % stress error over the probed range.
"""
import numpy as np


def wall_shear_rate(tau_y, K, n, tau_w):
    return (np.maximum(np.asarray(tau_w) - tau_y, 0.0) / K) ** (1.0 / np.asarray(n))


def flow_curve_log_rms(ty_hat, K_hat, n_hat, ty_ref, K_ref, n_ref, tau_w, decades=2.0, npts=50):
    ty_hat, K_hat, n_hat, ty_ref, K_ref, n_ref, tau_w = (np.atleast_1d(np.asarray(a, dtype=float)) for a in
                                                         (ty_hat, K_hat, n_hat, ty_ref, K_ref, n_ref, tau_w))
    gw = wall_shear_rate(ty_ref, K_ref, n_ref, tau_w)
    s = np.linspace(-decades, 0.0, npts)
    gd = gw[:, None] * 10.0 ** s[None, :]
    t_ref = ty_ref[:, None] + K_ref[:, None] * gd ** n_ref[:, None]
    t_hat = ty_hat[:, None] + K_hat[:, None] * gd ** n_hat[:, None]
    return np.sqrt(np.mean(np.log(t_hat / t_ref) ** 2, axis=1))


def stress_at(gd, tau_y, K, n):
    return tau_y + K * gd ** n
