"""Exact analytical forward model for laminar Herschel-Bulkley (HB) pipe flow.

Scope: steady, fully developed, axisymmetric, incompressible,
isothermal laminar flow of a single HB material in a circular pipe of radius R
driven by a known pressure gradient G = -dp/dz > 0. No wall slip unless the
explicit ``u_slip`` argument of :func:`hb_velocity_slip` is used.

Constitutive law (yielded region): tau = tau_y + K * gamma_dot**n,
gamma_dot = 0 where tau <= tau_y (rigid plug).

Notation used throughout the code base
---------------------------------------
x      = r / R                       normalized radius in [0, 1]
tau_w  = G R / 2                     wall shear stress [Pa]
beta   = tau_y / tau_w               plug radius fraction, flow requires beta < 1
p      = 1 + 1/n
gc     = (tau_w / K)**(1/n)          characteristic (wall, yield-free) shear rate [1/s]
kappa  = ln(K / tau_w)               log stress-normalized consistency (K/tau_w in s^n)
         so that gc = exp(-kappa / n)

Velocity (exact):
    u(x) = R * n/(n+1) * gc * [ (1-beta)**p - max(x-beta, 0)**p ]

The inference coordinates theta = (beta, n, kappa) are used by the NLS baseline
and the MLPs. Given known tau_w they map one-to-one to (tau_y, K, n):
    tau_y = beta * tau_w,  K = tau_w * exp(kappa).
In these coordinates u/R depends only on (x, theta): the inverse map is exactly
invariant to the absolute stress level tau_w, which is what lets a model trained
on one stress range be applied to materials with very different tau_y and K.

All functions use SI units: m, s, Pa, m/s.
"""
from __future__ import annotations

import numpy as np

__all__ = [
    "wall_stress",
    "pressure_gradient_from_wall_stress",
    "hb_shear_rate",
    "hb_velocity",
    "hb_velocity_slip",
    "hb_velocity_theta",
    "hb_velocity_theta_jacobian",
    "hb_velocity_numerical",
    "hb_bulk_velocity",
    "hb_flow_rate",
    "theta_from_physical",
    "physical_from_theta",
    "reynolds_metzner_reed",
    "reynolds_generalized_madlener",
    "is_flowing",
]


# ---------------------------------------------------------------------------
# Basic relations
# ---------------------------------------------------------------------------
def wall_stress(G, R):
    """Wall shear stress tau_w = G R / 2 [Pa] from pressure gradient G [Pa/m] and radius R [m]."""
    G = np.asarray(G, dtype=float)
    R = np.asarray(R, dtype=float)
    if np.any(R <= 0):
        raise ValueError("pipe radius R must be positive")
    if np.any(G <= 0):
        raise ValueError("pressure gradient G = -dp/dz must be positive")
    return 0.5 * G * R


def pressure_gradient_from_wall_stress(tau_w, R):
    """Inverse of :func:`wall_stress`: G = 2 tau_w / R [Pa/m]."""
    return 2.0 * np.asarray(tau_w, dtype=float) / np.asarray(R, dtype=float)


def _check_params(tau_y, K, n):
    tau_y = np.asarray(tau_y, dtype=float)
    K = np.asarray(K, dtype=float)
    n = np.asarray(n, dtype=float)
    if np.any(tau_y < 0):
        raise ValueError("yield stress tau_y must be >= 0")
    if np.any(K <= 0):
        raise ValueError("consistency K must be > 0")
    if np.any(n <= 0):
        raise ValueError("flow index n must be > 0")
    return tau_y, K, n


def is_flowing(tau_y, tau_w):
    """True where the wall stress exceeds the yield stress (a sheared layer exists)."""
    return np.asarray(tau_y, dtype=float) < np.asarray(tau_w, dtype=float)


# ---------------------------------------------------------------------------
# Shear rate and velocity in physical parameters
# ---------------------------------------------------------------------------
def hb_shear_rate(r, tau_y, K, n, R, G):
    """Magnitude of the shear rate |du/dr| [1/s] at radius r.

    gamma_dot(r) = [max(tau_w r/R - tau_y, 0) / K]**(1/n)
    """
    tau_y, K, n = _check_params(tau_y, K, n)
    r = np.asarray(r, dtype=float)
    tau_w = wall_stress(G, R)
    excess = np.maximum(tau_w * r / R - tau_y, 0.0)
    return (excess / K) ** (1.0 / n)


def hb_velocity(r, tau_y, K, n, R, G):
    """Exact no-slip axial velocity u(r) [m/s] of fully developed laminar HB pipe flow.

    Parameters broadcast against each other with numpy rules. Where tau_w <= tau_y
    the material does not flow and u = 0 is returned (rigid, fully plugged pipe).
    """
    tau_y, K, n = _check_params(tau_y, K, n)
    r = np.asarray(r, dtype=float)
    R = np.asarray(R, dtype=float)
    if np.any(r < -1e-12 * R) or np.any(r > R * (1 + 1e-12)):
        raise ValueError("radial positions must satisfy 0 <= r <= R")
    tau_w = wall_stress(G, R)
    beta = np.minimum(tau_y / tau_w, 1.0)
    x = np.clip(r / R, 0.0, 1.0)
    p = 1.0 + 1.0 / n
    gc = (tau_w / K) ** (1.0 / n)
    shape = (1.0 - beta) ** p - np.maximum(x - beta, 0.0) ** p
    u = R * n / (n + 1.0) * gc * shape
    return np.where(beta < 1.0, u, 0.0)


def hb_velocity_slip(r, tau_y, K, n, R, G, u_slip):
    """No-slip HB profile plus a uniform apparent wall-slip velocity u_slip >= 0 [m/s].

    This is the common 'plug-shift' slip model (e.g. Hadj Arab et al. 2024, Eq. 2 + Us).
    It is NOT used to generate the baseline synthetic data; it exists to quantify
    the experimentally observed model mismatch.
    """
    u_slip = np.asarray(u_slip, dtype=float)
    if np.any(u_slip < 0):
        raise ValueError("u_slip must be >= 0")
    return hb_velocity(r, tau_y, K, n, R, G) + u_slip


# ---------------------------------------------------------------------------
# Inference coordinates theta = (beta, n, kappa)
# ---------------------------------------------------------------------------
def theta_from_physical(tau_y, K, n, tau_w):
    """(tau_y, K, n) + known tau_w  ->  (beta, n, kappa)."""
    tau_y, K, n = _check_params(tau_y, K, n)
    tau_w = np.asarray(tau_w, dtype=float)
    return tau_y / tau_w, n, np.log(K / tau_w)


def physical_from_theta(beta, n, kappa, tau_w):
    """(beta, n, kappa) + known tau_w  ->  (tau_y, K, n)."""
    tau_w = np.asarray(tau_w, dtype=float)
    return np.asarray(beta) * tau_w, tau_w * np.exp(np.asarray(kappa)), np.asarray(n, dtype=float)


def _shape_terms(x, beta, n):
    """Return p, a=(1-beta), s=max(x-beta,0), B=a**p - s**p (all broadcast)."""
    p = 1.0 + 1.0 / n
    a = np.clip(1.0 - beta, 0.0, None)
    s = np.maximum(x - beta, 0.0)
    B = a ** p - s ** p
    return p, a, s, B


def hb_velocity_theta(x, beta, n, kappa, R=1.0):
    """Velocity in inference coordinates: u(x) = R * n/(n+1) * exp(-kappa/n) * B(x; beta, n).

    With R=1 this returns u/R in [1/s]. Requires 0 <= beta < 1 and n > 0 (not checked
    for speed; callers keep theta inside the admissible box).
    """
    x = np.asarray(x, dtype=float)
    beta = np.asarray(beta, dtype=float)
    n = np.asarray(n, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    _, _, _, B = _shape_terms(x, beta, n)
    return R * n / (n + 1.0) * np.exp(-kappa / n) * B


def hb_velocity_theta_jacobian(x, beta, n, kappa, R=1.0):
    """Analytic derivatives of :func:`hb_velocity_theta` w.r.t. (beta, n, kappa).

    Returns (u, du_dbeta, du_dn, du_dkappa), each broadcast to a common shape.
    The derivative w.r.t. beta is continuous across the yield surface because
    d/dbeta s**p = -p s**(p-1) -> 0 as s -> 0 (p - 1 = 1/n > 0).
    """
    x = np.asarray(x, dtype=float)
    beta = np.asarray(beta, dtype=float)
    n = np.asarray(n, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    p, a, s, B = _shape_terms(x, beta, n)
    pref = R * n / (n + 1.0) * np.exp(-kappa / n)
    u = pref * B

    # d/dbeta
    dB_dbeta = -p * a ** (p - 1.0) + p * s ** (p - 1.0) * (s > 0)
    du_dbeta = pref * dB_dbeta

    # d/dn: prefactor and exponent p = 1 + 1/n
    with np.errstate(divide="ignore", invalid="ignore"):
        a_log = np.where(a > 0, a ** p * np.log(np.where(a > 0, a, 1.0)), 0.0)
        s_log = np.where(s > 0, s ** p * np.log(np.where(s > 0, s, 1.0)), 0.0)
    dB_dp = a_log - s_log
    dp_dn = -1.0 / n ** 2
    dlogpref_dn = 1.0 / n - 1.0 / (n + 1.0) + kappa / n ** 2
    du_dn = u * dlogpref_dn + pref * dB_dp * dp_dn

    # d/dkappa
    du_dkappa = -u / n
    shape = np.broadcast(u, du_dbeta, du_dn, du_dkappa).shape
    return tuple(np.broadcast_to(v, shape) for v in (u, du_dbeta, du_dn, du_dkappa))


# ---------------------------------------------------------------------------
# Independent numerical check and integral quantities
# ---------------------------------------------------------------------------
def hb_velocity_numerical(r, tau_y, K, n, R, G, rtol=1e-11):
    """u(r) = integral_r^R gamma_dot(s) ds by adaptive quadrature (scalar params).

    Used only for validation of the closed form; independent of it.
    """
    from scipy.integrate import quad

    tau_y, K, n = (float(v) for v in _check_params(tau_y, K, n))
    R = float(R)
    tau_w = float(wall_stress(G, R))
    r_plug = min(tau_y / tau_w, 1.0) * R

    def gd(s):
        return float(hb_shear_rate(s, tau_y, K, n, R, G))

    out = []
    for ri in np.atleast_1d(np.asarray(r, dtype=float)):
        lo = max(ri, r_plug)
        if lo >= R:
            out.append(0.0)
            continue
        val, _ = quad(gd, lo, R, epsabs=0.0, epsrel=rtol, limit=200)
        out.append(val)
    return np.asarray(out).reshape(np.shape(r))


def hb_bulk_velocity(tau_y, K, n, R, G):
    """Closed-form bulk (area-averaged) velocity U = Q / (pi R^2) [m/s].

    U = 2 A [ a^p/2 - a^(p+2)/(p+2) - beta a^(p+1)/(p+1) ],  a = 1 - beta,
    A = R n/(n+1) gc. Derived by integrating u(x) x dx; checked numerically in tests.
    """
    tau_y, K, n = _check_params(tau_y, K, n)
    tau_w = wall_stress(G, R)
    beta = np.minimum(tau_y / tau_w, 1.0)
    p = 1.0 + 1.0 / n
    a = 1.0 - beta
    A = np.asarray(R) * n / (n + 1.0) * (tau_w / K) ** (1.0 / n)
    U = 2.0 * A * (a ** p / 2.0 - a ** (p + 2.0) / (p + 2.0) - beta * a ** (p + 1.0) / (p + 1.0))
    return np.where(beta < 1.0, U, 0.0)


def hb_flow_rate(tau_y, K, n, R, G):
    """Volumetric flow rate Q [m^3/s]."""
    return np.pi * np.asarray(R, dtype=float) ** 2 * hb_bulk_velocity(tau_y, K, n, R, G)


# ---------------------------------------------------------------------------
# Reynolds numbers for the laminar filter of the simulated flows
# ---------------------------------------------------------------------------
def reynolds_metzner_reed(U, tau_w, rho=1000.0):
    """Metzner-Reed Reynolds number written through the wall stress: Re_MR = 8 rho U^2 / tau_w.

    Identical to rho U^(2-n') D^n' / (K' 8^(n'-1)) with K' defined by tau_w = K'(8U/D)^n'.
    """
    return 8.0 * rho * np.asarray(U, dtype=float) ** 2 / np.asarray(tau_w, dtype=float)


def reynolds_generalized_madlener(U, tau_y, K, n, D, rho=1000.0):
    """Generalized HB Reynolds number of Madlener et al. (2009), as used by Hadj Arab et al. (2024, Eqs. 7-8).

    Re_gen = rho U^(2-n) D^n / [ (tau_y/8)(D/U)^n + K ((3m+1)/(4m))^n 8^(n-1) ],
    m = n K (8U/D)^n / (tau_y + K (8U/D)^n).
    """
    U = np.asarray(U, dtype=float)
    tau_y, K, n = _check_params(tau_y, K, n)
    sr = 8.0 * U / D
    m = n * K * sr ** n / (tau_y + K * sr ** n)
    denom = (tau_y / 8.0) * (D / U) ** n + K * ((3.0 * m + 1.0) / (4.0 * m)) ** n * 8.0 ** (n - 1.0)
    return rho * U ** (2.0 - n) * D ** n / denom
