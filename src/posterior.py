"""Exact Bayesian posterior of theta = (beta, n, kappa[, phi]) under the networks' training model.

The training generator draws tau_y ~ U, K ~ log U, n ~ U, beta ~ U (and phi ~ U for the slip model), sets
tau_w = tau_y / beta, and keeps a draw only if the flow is laminar (Metzner-Reed Reynolds number) and measurable
(centreline velocity in a fixed range). In the inference coordinates this prior has a closed form. For fixed
(beta, n, phi), kappa = ln K + ln(beta / tau_y) is a shift of ln K, so

    p(beta, n, kappa, phi)  is proportional to  the length of the set of tau_y values that are allowed,

where tau_y must lie in its prior range, K = tau_y e^kappa / beta must lie in its prior range, and
Re = 8 rho U^2 beta / tau_y must not exceed the laminar limit. The measurability filter depends on theta only.
The likelihood is the generator's noise model: independent Gaussian noise with standard deviation
s x (clean centreline velocity), which also depends on theta only.

The posterior is sampled by adaptive importance sampling with likelihood tempering: draws from the prior give a first
estimate of where the posterior lies at a temperature low enough for a healthy effective sample size, a multivariate
Student-t proposal is then refitted while the temperature rises to one, and the final estimate uses a large sample
from the last proposal mixed with a wider one. The proposal lives in the coordinates
psi = (beta, n, ln centreline velocity[, wall velocity / centreline velocity]), which the data determine almost
directly, so that the posterior is close to a product there even when it is a thin curved sheet in theta. The result
is checked against a brute-force quadrature in tests/test_posterior.py. The effective sample size of every posterior
is stored with the results.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln

from src.models import bulk_v, get_spec
from src.sample_synthetic import _draw
from src import physics as ph

NU = 5.0            # degrees of freedom of the Student-t proposal
ESS_STEP = 400.0    # effective sample size kept while the temperature rises
N_ADAPT = 20_000    # draws per adaptation step
N_FINAL = 100_000   # draws per batch of the final estimate
ESS_FINAL = 5000.0  # effective sample size required of the final estimate
N_MAX = 1_000_000   # cap on the final draws
N_POOL = 200_000    # prior draws used to start


def log_prior(cfg, th):
    """Log of the (unnormalized) training prior density at theta (N, d). -inf outside its support."""
    pr = cfg["prior"]
    for k, kind in (("tau_y", "uniform"), ("K", "loguniform"), ("n", "uniform"), ("beta", "uniform")):
        if pr[k]["dist"] != kind:
            raise ValueError(f"closed-form prior needs {k} ~ {kind}")
    model = cfg.get("model", "noslip")
    R, rho = cfg["geometry"]["R"], cfg["fluid"]["rho"]
    lo_u, hi_u = cfg["fluid"]["u_center_range"]
    th = np.atleast_2d(np.asarray(th, dtype=float))
    beta, n, kappa = th[:, 0], th[:, 1], th[:, 2]
    phi = th[:, 3] if model == "slip" else np.zeros(len(th))
    ok = (beta >= pr["beta"]["low"]) & (beta <= pr["beta"]["high"]) & (n >= pr["n"]["low"]) & (n <= pr["n"]["high"])
    if model == "slip":
        ok &= (phi >= pr["phi"]["low"]) & (phi <= pr["phi"]["high"])
    out = np.full(len(th), -np.inf)
    if not ok.any():
        return out
    b, nn, k, f = beta[ok], n[ok], kappa[ok], phi[ok]
    thk = np.c_[b, nn, k, f][:, :th.shape[1]]
    v0 = nn / (nn + 1.0) * np.exp(-k / nn) * (1.0 - b) ** (1.0 + 1.0 / nn)   # no-slip centreline velocity / R
    uc = R * v0 * (1.0 + f)
    U = R * bulk_v(thk, model)
    with np.errstate(over="ignore"):
        scale = b * np.exp(-k)                                                  # tau_y / K at this theta
    lo = np.maximum.reduce([np.full(len(b), pr["tau_y"]["low"]), pr["K"]["low"] * scale,
                            8.0 * rho * U ** 2 * b / cfg["fluid"]["Re_MR_max"]])
    hi = np.minimum(pr["tau_y"]["high"], pr["K"]["high"] * scale)
    length = hi - lo
    good = (length > 0) & (uc >= lo_u) & (uc <= hi_u)
    val = np.full(len(b), -np.inf)
    val[good] = np.log(length[good])
    out[ok] = val
    return out


def log_like(cfg, x, v_obs, th, noise):
    """Gaussian log-likelihood of the observed v = u / R under the generator's noise model."""
    model = cfg.get("model", "noslip")
    th = np.atleast_2d(np.asarray(th, dtype=float))
    v = get_spec(model)["fn"](x, th)[0]
    b, nn, k = th[:, 0], th[:, 1], th[:, 2]
    f = th[:, 3] if model == "slip" else 0.0
    vc = nn / (nn + 1.0) * np.exp(-k / nn) * np.clip(1.0 - b, 0.0, None) ** (1.0 + 1.0 / nn) * (1.0 + f)
    sig = noise * np.maximum(vc, 1e-300)
    r = (v - v_obs[None, :]) / sig[:, None]
    return -0.5 * np.einsum("ij,ij->i", r, r) - len(x) * np.log(sig)


def prior_pool(cfg, n_target, rng):
    """theta draws from the training generator (priors and filters), as in src.sample_synthetic."""
    R, rho = cfg["geometry"]["R"], cfg["fluid"]["rho"]
    lo, hi = cfg["fluid"]["u_center_range"]
    slip = "phi" in cfg["prior"]
    keep, n_kept = [], 0
    while n_kept < n_target:
        b = 2 * (n_target - n_kept) + 1000
        ty, K = _draw(cfg["prior"]["tau_y"], rng, b), _draw(cfg["prior"]["K"], rng, b)
        n, beta = _draw(cfg["prior"]["n"], rng, b), _draw(cfg["prior"]["beta"], rng, b)
        phi = _draw(cfg["prior"]["phi"], rng, b) if slip else np.zeros(b)
        tw = ty / beta
        G = ph.pressure_gradient_from_wall_stress(tw, R)
        uc_ns = ph.hb_velocity(0.0, ty, K, n, R, G)
        U = ph.hb_bulk_velocity(ty, K, n, R, G) + phi * uc_ns
        uc = uc_ns * (1.0 + phi)
        ok = (ph.reynolds_metzner_reed(U, tw, rho) <= cfg["fluid"]["Re_MR_max"]) & (uc >= lo) & (uc <= hi)
        keep.append(np.c_[beta[ok], n[ok], np.log(K[ok] / tw[ok]), phi[ok]])
        n_kept += int(ok.sum())
    return np.vstack(keep)[:n_target, :4 if slip else 3]


def to_psi(th):
    """theta -> psi = (beta, n, a = ln[v0 (1 + phi)], w = phi / (1 + phi)); v0 is the no-slip centreline velocity / R."""
    th = np.atleast_2d(th)
    b, n, k = th[:, 0], th[:, 1], th[:, 2]
    lv0 = np.log(n / (n + 1.0)) - k / n + (1.0 + 1.0 / n) * np.log1p(-b)
    if th.shape[1] == 3:
        return np.c_[b, n, lv0]
    f = th[:, 3]
    return np.c_[b, n, lv0 + np.log1p(f), f / (1.0 + f)]


def from_psi(ps):
    """psi -> (theta, log |d theta / d psi|, valid). Rows that are not valid get theta = nan."""
    ps = np.atleast_2d(ps)
    b, n, a = ps[:, 0], ps[:, 1], ps[:, 2]
    slip = ps.shape[1] == 4
    w = ps[:, 3] if slip else np.zeros(len(ps))
    ok = (b > 0.0) & (b < 1.0) & (n > 0.0) & (w >= 0.0) & (w < 1.0)
    th = np.full(ps.shape, np.nan)
    logj = np.full(len(ps), -np.inf)
    bo, no, ao, wo = b[ok], n[ok], a[ok], w[ok]
    f = wo / (1.0 - wo)
    k = no * (np.log(no / (no + 1.0)) + (1.0 + 1.0 / no) * np.log1p(-bo) + np.log1p(f) - ao)
    th[ok, 0], th[ok, 1], th[ok, 2] = bo, no, k
    logj[ok] = np.log(no)
    if slip:
        th[ok, 3] = f
        logj[ok] -= 2.0 * np.log1p(-wo)
    return th, logj, ok


def _target(cfg, x, v_obs, noise, ps):
    """theta, log prior density in psi coordinates and log-likelihood at proposal points psi (kept rows only)."""
    th, logj, ok = from_psi(ps)
    lp = np.full(len(ps), -np.inf)
    lp[ok] = log_prior(cfg, th[ok]) + logj[ok]
    keep = np.isfinite(lp)
    return keep, th[keep], lp[keep], log_like(cfg, x, v_obs, th[keep], noise)


def _ess(logw):
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / np.sum(w ** 2))


def _moments(th, logw):
    w = np.exp(logw - logw.max())
    w /= w.sum()
    mu = w @ th
    d = th - mu
    return mu, (d * w[:, None]).T @ d


def _temperature(ll, base, t_lo, target):
    """Largest temperature in [t_lo, 1] whose weights exp(base + t ll) keep an effective sample size >= target."""
    if _ess(base + ll) >= target:
        return 1.0
    a, b = t_lo, 1.0
    for _ in range(40):
        t = 0.5 * (a + b)
        if _ess(base + t * ll) >= target:
            a = t
        else:
            b = t
    return a


def _t_logpdf(z, d):
    """Log density of a standard multivariate Student-t with NU degrees of freedom at whitened points z (N, d)."""
    q = np.einsum("ij,ij->i", z, z)
    return gammaln((NU + d) / 2) - gammaln(NU / 2) - 0.5 * d * np.log(NU * np.pi) - 0.5 * (NU + d) * np.log1p(q / NU)


def _t_draw(rng, mu, L, n):
    d = len(mu)
    z = rng.standard_normal((n, d)) / np.sqrt(rng.chisquare(NU, n) / NU)[:, None]
    return mu + z @ L.T, z


def _chol(S, floor):
    S = 0.5 * (S + S.T) + np.diag(floor ** 2)
    return np.linalg.cholesky(S)


def sample_posterior(cfg, x, v_obs, noise, rng, pool=None, pool_v=None, return_samples=False):
    """Posterior mean, standard deviation, covariance and mode of theta given v_obs = u_obs / R at radii x.

    pool, pool_v: prior draws and their model velocities (shared between profiles to save time).
    Returns a dict; with return_samples=True it also holds the final weighted sample (theta, weights).
    """
    model = cfg.get("model", "noslip")
    d = 4 if model == "slip" else 3
    x = np.asarray(x, dtype=float)
    v_obs = np.asarray(v_obs, dtype=float)
    if pool is None:
        pool = prior_pool(cfg, N_POOL, rng)
    # stage 0: prior draws, likelihood tempered so that the effective sample size is healthy
    ll = log_like(cfg, x, v_obs, pool, noise) if pool_v is None else _pool_like(pool, pool_v, v_obs, noise, model)
    pool_psi = to_psi(pool)
    t = _temperature(ll, np.zeros(len(ll)), 0.0, ESS_STEP)
    mu, S = _moments(pool_psi, t * ll)
    span = pool_psi.max(0) - pool_psi.min(0)
    floor = 1e-7 * span
    n_steps, after = 0, 0
    for n_steps in range(1, 41):
        L = _chol(4.0 * S if t < 1.0 else 2.0 * S, floor)   # wider while the target is still moving
        ps, z = _t_draw(rng, mu, L, N_ADAPT)
        logq = _t_logpdf(z, d) - np.log(np.diag(L)).sum()
        keep, _, lp, lli = _target(cfg, x, v_obs, noise, ps)
        if not keep.any():
            S = 4.0 * S
            continue
        base = lp - logq[keep]
        after += int(t >= 1.0)
        t = max(t, _temperature(lli, base, t, ESS_STEP))
        mu, S = _moments(ps[keep], base + t * lli)
        if after >= 3:      # three refits at the full likelihood
            break
    # final estimate: mixture of the fitted proposal and a wider one, weighted with the mixture density; more draws are
    # added until the effective sample size reaches ESS_FINAL (or the cap N_MAX)
    L1, L2 = _chol(1.5 * S, floor), _chol(9.0 * S, floor)
    parts, n_drawn = [], 0
    while True:
        n1 = int(0.8 * N_FINAL)
        ps = np.vstack([_t_draw(rng, mu, L1, n1)[0], _t_draw(rng, mu, L2, N_FINAL - n1)[0]])
        n_drawn += N_FINAL
        lq1 = _t_logpdf(np.linalg.solve(L1, (ps - mu).T).T, d) - np.log(np.diag(L1)).sum()
        lq2 = _t_logpdf(np.linalg.solve(L2, (ps - mu).T).T, d) - np.log(np.diag(L2)).sum()
        lqa = np.logaddexp(np.log(0.8) + lq1, np.log(0.2) + lq2)
        keep, tha, lpa, lla = _target(cfg, x, v_obs, noise, ps)
        parts.append((tha, lpa + lla, lqa[keep], from_psi(ps[keep])[1]))
        th = np.vstack([q[0] for q in parts])
        logw = np.concatenate([q[1] - q[2] for q in parts])
        if _ess(logw) >= ESS_FINAL or n_drawn >= N_MAX:
            break
    # log posterior density in theta coordinates (for the mode): remove the Jacobian of the sampling coordinates
    logpost = np.concatenate([q[1] - q[3] for q in parts])
    share_inside = len(th) / n_drawn
    w = np.exp(logw - logw.max())
    w /= w.sum()
    mean = w @ th
    dev = th - mean
    cov = (dev * w[:, None]).T @ dev
    # mode in theta coordinates: the best samples, each polished by a derivative-free search (the prior has edges)
    def neg(tv):
        p = log_prior(cfg, tv[None, :])[0]
        return 1e300 if not np.isfinite(p) else -(p + log_like(cfg, x, v_obs, tv[None, :], noise)[0])
    sd_ = np.sqrt(np.diag(cov))
    mode, best = None, np.inf
    for i0 in np.argsort(logpost)[::-1][[0, 20, 200]]:
        res = minimize(neg, th[i0], method="Nelder-Mead",
                       options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000, initial_simplex=_simplex(th[i0], sd_)))
        cand, val = (res.x, res.fun) if res.fun <= -logpost[i0] else (th[i0], -logpost[i0])
        if val < best:
            mode, best = cand, val
    out = dict(mean=mean, sd=np.sqrt(np.diag(cov)), cov=cov, mode=mode, ess=float(1.0 / np.sum(w ** 2)),
               steps=n_steps, temperature=float(t), share_inside=float(share_inside), n_drawn=int(n_drawn))
    if return_samples:
        out["theta"], out["weights"] = th, w
    return out


def _simplex(x0, sd):
    s = np.maximum(0.2 * sd, 1e-8)
    return np.vstack([x0] + [x0 + np.eye(len(x0))[i] * s[i] * (-1.0) ** i for i in range(len(x0))])


def _pool_like(pool, pool_v, v_obs, noise, model):
    b, nn, k = pool[:, 0], pool[:, 1], pool[:, 2]
    f = pool[:, 3] if model == "slip" else 0.0
    vc = nn / (nn + 1.0) * np.exp(-k / nn) * (1.0 - b) ** (1.0 + 1.0 / nn) * (1.0 + f)
    sig = noise * vc
    r = (pool_v - v_obs[None, :]) / sig[:, None]
    return -0.5 * np.einsum("ij,ij->i", r, r) - pool_v.shape[1] * np.log(sig)
