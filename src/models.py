"""Forward-model specifications in inference coordinates (shared by generator, NLS and MLPs).

noslip : theta = (beta, n, kappa)            v(x) = v_ns(x)
slip   : theta = (beta, n, kappa, phi)       v(x) = v_ns(x) + phi * v_ns(0)

v = u / R [1/s]; v_ns is the exact laminar HB no-slip profile (src.physics.hb_velocity_theta).
phi >= 0 is the apparent slip velocity as a fraction of the no-slip centreline velocity, i.e. the
uniform 'plug-shift' slip model (Hadj Arab et al. 2024 Eq. 2 + U_s). Making the slip velocity a
fraction of the no-slip centreline keeps the model invariant to tau_w exactly like the no-slip one.
"""
import numpy as np

from src import physics as ph


def _ns(x, th):
    return ph.hb_velocity_theta_jacobian(x, th[..., 0:1], th[..., 1:2], th[..., 2:3])


def v_noslip(x, th):
    """x: (m,), th: (B, 3) -> v (B, m), J (B, m, 3)."""
    v, db, dn, dk = _ns(x[None, :], th)
    return v, np.stack([db, dn, dk], axis=-1)


def v_slip(x, th):
    """x: (m,), th: (B, 4) -> v (B, m), J (B, m, 4)."""
    v, db, dn, dk = _ns(x[None, :], th[..., :3])
    v0, db0, dn0, dk0 = _ns(np.zeros((1, 1)), th[..., :3])
    phi = th[..., 3:4]
    vt = v + phi * v0
    J = np.stack([db + phi * db0, dn + phi * dn0, dk + phi * dk0, np.broadcast_to(v0, v.shape)], axis=-1)
    return vt, J


SPECS = {
    "noslip": dict(names=("beta", "n", "kappa"), fn=v_noslip),
    "slip": dict(names=("beta", "n", "kappa", "phi"), fn=v_slip),
}


def get_spec(name):
    return SPECS[name]


def theta_columns(name):
    return list(SPECS[name]["names"])


def bulk_v(th, model="noslip"):
    """Bulk velocity divided by R, U/R [1/s], closed form in theta coordinates.

    U/R = 2 c e^{-kappa/n} [a^p/2 - a^{p+2}/(p+2) - beta a^{p+1}/(p+1)] (+ phi * v_ns(0) for slip),
    c = n/(n+1), a = 1 - beta, p = 1 + 1/n. Same formula as physics.hb_bulk_velocity (tested).
    """
    th = np.atleast_2d(np.asarray(th, dtype=float))
    beta, n, kappa = th[:, 0], th[:, 1], th[:, 2]
    p = 1.0 + 1.0 / n
    a = np.clip(1.0 - beta, 0.0, None)
    A = n / (n + 1.0) * np.exp(-kappa / n)
    U = 2.0 * A * (a ** p / 2.0 - a ** (p + 2.0) / (p + 2.0) - beta * a ** (p + 1.0) / (p + 1.0))
    if model == "slip":
        U = U + th[:, 3] * A * a ** p
    return U
