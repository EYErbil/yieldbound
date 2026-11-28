"""Exact posterior under the training model: closed-form prior and importance sampler (src/posterior.py)."""
import numpy as np

from src import posterior as po
from src.config import load_config
from src.models import get_spec


def _cfg(name):
    return load_config(f"configs/{name}.yaml")


def test_closed_form_prior_matches_generator():
    """Uniform draws weighted by the closed-form density reproduce the moments of the generator's draws."""
    for name in ("conf_noslip", "conf_slip"):
        cfg = _cfg(name)
        rng = np.random.default_rng(3)
        pool = po.prior_pool(cfg, 60_000, rng)
        assert np.isfinite(po.log_prior(cfg, pool)).all()      # every generator draw lies in the support
        lo, hi = pool.min(0) - 1e-9, pool.max(0) + 1e-9
        u = lo + rng.uniform(size=(600_000, pool.shape[1])) * (hi - lo)
        lp = po.log_prior(cfg, u)
        w = np.where(np.isfinite(lp), np.exp(lp - lp[np.isfinite(lp)].max()), 0.0)
        w /= w.sum()
        mean = w @ u
        sd = np.sqrt(w @ (u - mean) ** 2)
        assert np.allclose(mean, pool.mean(0), atol=0.02 * pool.std(0).max())
        assert np.allclose(sd, pool.std(0), rtol=0.03)


def test_coordinate_maps_round_trip_and_jacobian():
    for name in ("conf_noslip", "conf_slip"):
        pool = po.prior_pool(_cfg(name), 200, np.random.default_rng(0))
        ps = po.to_psi(pool)
        th, logj, ok = po.from_psi(ps)
        assert ok.all() and np.allclose(th, pool, atol=1e-12)
        d = pool.shape[1]
        for i in (0, 57, 199):       # log |d theta / d psi| against finite differences
            J = np.empty((d, d))
            for k in range(d):
                e = np.zeros(d)
                e[k] = 1e-6
                J[:, k] = (po.from_psi(ps[i] + e)[0][0] - po.from_psi(ps[i] - e)[0][0]) / 2e-6
            assert np.isclose(np.log(abs(np.linalg.det(J))), logj[i], atol=1e-5)


def test_sampler_matches_quadrature():
    """Posterior mean and standard deviation from the sampler against a brute-force grid (no slip, broad posterior)."""
    cfg = _cfg("conf_noslip")
    x = np.arange(4) / 3.0
    th_true = np.array([[0.30, 0.50, -1.6]])
    rng = np.random.default_rng(11)
    v = get_spec("noslip")["fn"](x, th_true)[0][0]
    noise = 0.05
    v_obs = v + rng.normal(0.0, noise * v[0], len(x))
    r = po.sample_posterior(cfg, x, v_obs, noise, np.random.default_rng(5))
    assert r["ess"] > 2000
    lo, hi = r["mean"] - 9 * r["sd"], r["mean"] + 9 * r["sd"]
    g = [np.linspace(lo[k], hi[k], 140) for k in range(3)]
    B, N, K = np.meshgrid(*g, indexing="ij")
    th = np.c_[B.ravel(), N.ravel(), K.ravel()]
    lp = po.log_prior(cfg, th)
    keep = np.isfinite(lp)
    logp = np.full(len(th), -np.inf)
    logp[keep] = lp[keep] + po.log_like(cfg, x, v_obs, th[keep], noise)
    w = np.exp(logp - logp.max())
    w /= w.sum()
    mean = w @ th
    sd = np.sqrt(w @ (th - mean) ** 2)
    assert np.allclose(r["mean"], mean, atol=0.03 * sd.max()) and np.all(np.abs(r["mean"] - mean) < 0.03 * sd)
    assert np.allclose(r["sd"], sd, rtol=0.03)
    # the mode found by the sampler is at least as probable as the best grid point
    best = th[np.argmax(logp)]
    f = lambda t: po.log_prior(cfg, t[None, :])[0] + po.log_like(cfg, x, v_obs, t[None, :], noise)[0]  # noqa: E731
    assert f(r["mode"]) >= f(best) - 1e-6
