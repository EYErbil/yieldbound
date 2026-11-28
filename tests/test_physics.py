"""Physics validation tests for src/physics.py."""
import numpy as np

from src import physics as ph

R = 7.5e-3  # m (15 mm ID pipe, matches Hadj Arab et al. 2024 geometry)
CASES = [
    # tau_y [Pa], K [Pa s^n], n [-], G [Pa/m]
    (1.475, 1.355, 0.465, 1990.0),
    (1.2, 1.22, 0.475, 830.0),
    (10.1, 5.6, 0.43, 7360.0),
    (0.4, 0.2, 0.70, 400.0),
    (2.0, 2.05, 0.36, 3000.0),
    (0.0, 0.5, 0.6, 500.0),
]


def test_no_slip_wall():
    for ty, K, n, G in CASES:
        assert abs(float(ph.hb_velocity(R, ty, K, n, R, G))) < 1e-15


def test_newtonian_limit():
    mu, G = 0.8, 1200.0
    r = np.linspace(0, R, 51)
    u = ph.hb_velocity(r, 0.0, mu, 1.0, R, G)
    u_ref = G * (R ** 2 - r ** 2) / (4 * mu)
    np.testing.assert_allclose(u, u_ref, rtol=1e-12, atol=1e-15)
    U = ph.hb_bulk_velocity(0.0, mu, 1.0, R, G)
    np.testing.assert_allclose(U, G * R ** 2 / (8 * mu), rtol=1e-12)


def test_power_law_limit():
    # tau_y = 0: u = R n/(n+1) (tau_w/K)^(1/n) [1 - x^(1+1/n)]
    K, n, G = 0.7, 0.5, 900.0
    tw = G * R / 2
    x = np.linspace(0, 1, 41)
    u = ph.hb_velocity(x * R, 0.0, K, n, R, G)
    ref = R * n / (n + 1) * (tw / K) ** (1 / n) * (1 - x ** (1 + 1 / n))
    np.testing.assert_allclose(u, ref, rtol=1e-12, atol=1e-16)


def test_bingham_limit_buckingham():
    # n = 1 (Bingham): plug velocity = tau_w R (1-beta)^2 / (2 mu_p)
    ty, mu, G = 1.0, 0.3, 1500.0
    tw = G * R / 2
    beta = ty / tw
    u0 = ph.hb_velocity(0.0, ty, mu, 1.0, R, G)
    np.testing.assert_allclose(u0, tw * R * (1 - beta) ** 2 / (2 * mu), rtol=1e-12)
    # Buckingham-Reiner flow rate: Q = pi R^3 tau_w/(4 mu) [1 - 4/3 b + 1/3 b^4]
    Q = ph.hb_flow_rate(ty, mu, 1.0, R, G)
    Q_ref = np.pi * R ** 3 * tw / (4 * mu) * (1 - 4 / 3 * beta + beta ** 4 / 3)
    np.testing.assert_allclose(Q, Q_ref, rtol=1e-12)


def test_closed_form_matches_quadrature():
    for ty, K, n, G in CASES:
        r = np.linspace(0, R, 23)
        u = ph.hb_velocity(r, ty, K, n, R, G)
        u_num = ph.hb_velocity_numerical(r, ty, K, n, R, G)
        scale = u.max()
        assert np.max(np.abs(u - u_num)) / scale < 1e-8, (ty, K, n, G)


def test_bulk_velocity_matches_quadrature():
    for ty, K, n, G in CASES:
        r = np.linspace(0, R, 20001)
        u = ph.hb_velocity(r, ty, K, n, R, G)
        _trap = getattr(np, "trapezoid", None) or np.trapz
        U_num = 2 * _trap(u * r, r) / R ** 2
        U = ph.hb_bulk_velocity(ty, K, n, R, G)
        assert abs(U - U_num) / U < 1e-6


def test_plug_flat_and_profile_monotone_nonnegative():
    for ty, K, n, G in CASES:
        tw = G * R / 2
        beta = ty / tw
        r = np.linspace(0, R, 2001)
        u = ph.hb_velocity(r, ty, K, n, R, G)
        assert np.all(u >= 0)
        assert np.all(np.diff(u) <= 1e-18), "profile must be non-increasing in r"
        plug = r <= beta * R
        if plug.sum() > 1:
            assert np.ptp(u[plug]) == 0.0, "plug must be exactly flat"


def test_shear_rate_is_minus_du_dr():
    for ty, K, n, G in CASES:
        r = np.linspace(0.05 * R, 0.995 * R, 200)
        h = 1e-9
        du = (ph.hb_velocity(r + h, ty, K, n, R, G) - ph.hb_velocity(r - h, ty, K, n, R, G)) / (2 * h)
        gd = ph.hb_shear_rate(r, ty, K, n, R, G)
        scale = gd.max()
        assert np.max(np.abs(-du - gd)) / scale < 1e-5


def test_constitutive_law_recovered():
    # tau(r) = tau_w r/R must equal tau_y + K gd^n wherever yielded
    ty, K, n, G = CASES[0]
    tw = G * R / 2
    r = np.linspace(0.6 * R, R, 50)
    gd = ph.hb_shear_rate(r, ty, K, n, R, G)
    np.testing.assert_allclose(tw * r / R, ty + K * gd ** n, rtol=1e-12)


def test_no_flow_below_yield():
    u = ph.hb_velocity(np.linspace(0, R, 5), 5.0, 1.0, 0.5, R, 100.0)  # tau_w = 0.375 < 5
    assert np.all(u == 0)
    assert not ph.is_flowing(5.0, 0.375)


def test_beta_edge_cases_continuous():
    K, n, G = 1.0, 0.5, 1000.0
    tw = G * R / 2
    # beta -> 0 approaches the power-law solution
    u_small = ph.hb_velocity(0.3 * R, 1e-10 * tw, K, n, R, G)
    u_pl = ph.hb_velocity(0.3 * R, 0.0, K, n, R, G)
    assert abs(u_small - u_pl) / u_pl < 1e-8
    # beta -> 1 velocity -> 0 continuously, scaling like (1-beta)^(1+1/n)
    for eps in (1e-2, 1e-3, 1e-4):
        u0 = ph.hb_velocity(0.0, (1 - eps) * tw, K, n, R, G)
        ref = R * n / (n + 1) * (tw / K) ** (1 / n) * eps ** (1 + 1 / n)
        np.testing.assert_allclose(u0, ref, rtol=1e-10)
        assert np.isfinite(u0)


def test_theta_coordinates_roundtrip_and_equivalence():
    for ty, K, n, G in CASES:
        tw = G * R / 2
        beta, nn, kappa = ph.theta_from_physical(ty, K, n, tw)
        ty2, K2, n2 = ph.physical_from_theta(beta, nn, kappa, tw)
        np.testing.assert_allclose([ty2, K2, n2], [ty, K, n], rtol=1e-13, atol=1e-15)
        x = np.linspace(0, 1, 17)
        np.testing.assert_allclose(
            ph.hb_velocity_theta(x, beta, nn, kappa, R=R), ph.hb_velocity(x * R, ty, K, n, R, G), rtol=1e-12, atol=1e-18
        )


def test_tau_w_scale_invariance():
    # Same (beta, n, kappa) at different absolute stress levels gives identical u/R.
    beta, n, kappa = 0.4, 0.5, -1.0
    x = np.linspace(0, 1, 11)
    out = []
    for tw in (0.5, 5.0, 50.0):
        ty, K, nn = ph.physical_from_theta(beta, n, kappa, tw)
        G = 2 * tw / R
        out.append(ph.hb_velocity(x * R, ty, K, nn, R, G) / R)
    np.testing.assert_allclose(out[0], out[1], rtol=1e-12)
    np.testing.assert_allclose(out[0], out[2], rtol=1e-12)


def test_analytic_jacobian_matches_finite_differences():
    rng = np.random.default_rng(0)
    x = np.linspace(0, 0.95, 8)
    for _ in range(50):
        beta = rng.uniform(0.05, 0.85)
        n = rng.uniform(0.3, 1.0)
        kappa = rng.uniform(-5, 1)
        # stay away from the non-smooth point x == beta (FD is invalid there)
        if np.min(np.abs(x - beta)) < 2e-3:
            continue
        u, db, dn, dk = ph.hb_velocity_theta_jacobian(x, beta, n, kappa)
        h = 1e-6
        fd_b = (ph.hb_velocity_theta(x, beta + h, n, kappa) - ph.hb_velocity_theta(x, beta - h, n, kappa)) / (2 * h)
        fd_n = (ph.hb_velocity_theta(x, beta, n + h, kappa) - ph.hb_velocity_theta(x, beta, n - h, kappa)) / (2 * h)
        fd_k = (ph.hb_velocity_theta(x, beta, n, kappa + h) - ph.hb_velocity_theta(x, beta, n, kappa - h)) / (2 * h)
        sc = np.max(np.abs(u)) + 1e-300
        for an, fd in ((db, fd_b), (dn, fd_n), (dk, fd_k)):
            assert np.max(np.abs(an - fd)) / sc < 1e-6


def test_reynolds_definitions_consistent():
    # Newtonian: Re_MR = 8 rho U^2 / tau_w = rho U D / mu ; Madlener reduces to the same.
    mu, G, rho = 0.01, 50.0, 1000.0
    U = ph.hb_bulk_velocity(0.0, mu, 1.0, R, G)
    tw = ph.wall_stress(G, R)
    Re_N = rho * U * 2 * R / mu
    np.testing.assert_allclose(ph.reynolds_metzner_reed(U, tw, rho), Re_N, rtol=1e-12)
    np.testing.assert_allclose(ph.reynolds_generalized_madlener(U, 0.0, mu, 1.0, 2 * R, rho), Re_N, rtol=1e-12)


def test_slip_model_is_uniform_shift():
    ty, K, n, G = CASES[0]
    r = np.linspace(0, R, 9)
    d = ph.hb_velocity_slip(r, ty, K, n, R, G, 0.01) - ph.hb_velocity(r, ty, K, n, R, G)
    np.testing.assert_allclose(d, 0.01)


def test_flow_curve_metric():
    from src.metrics import flow_curve_log_rms, wall_shear_rate

    assert flow_curve_log_rms(1.5, 1.3, 0.46, 1.5, 1.3, 0.46, 7.0)[0] == 0.0
    # 10 % uniform stress error -> ln(1.1)
    e = flow_curve_log_rms(1.65, 1.43, 0.46, 1.5, 1.3, 0.46, 7.0)[0]
    assert abs(e - np.log(1.1)) < 1e-12
    gw = wall_shear_rate(1.5, 1.3, 0.46, 7.0)
    assert abs(1.5 + 1.3 * gw ** 0.46 - 7.0) < 1e-12
