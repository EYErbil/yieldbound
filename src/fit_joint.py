"""Material-level joint NLS: one HB law shared by all pressure drops of one fluid.

Parameters: tau_y [Pa], ln K, n (shared) + one apparent slip velocity per profile (slip model)
or none (no-slip model). Residuals of each profile are scaled by its observed max |u| so each
pressure drop carries comparable weight. Uses only velocities, radii, R and each profile's G.

Added after observing (on F1, with labels visible) that per-profile fits scatter strongly. Reported alongside
per-profile fits, never instead of them.
"""
import time

import numpy as np
from scipy.optimize import least_squares

from src import physics as ph


def _profile_u(x, R, G, ty, lnK, n):
    return ph.hb_velocity(x * R, ty, np.exp(lnK), n, R, G)


def fit_material(profiles, R, slip=True, bounds=None, n_starts=5, rng=None, prior=None):
    """profiles: list of (x, u_obs, G). Returns dict(tau_y, K, n, u_slip list, cost, time_s).

    prior=None -> joint least squares. prior=dict(mu, sd, noise_rel) -> joint MAP fit: velocity residuals are divided
    by the assumed noise (noise_rel x observed maximum of each profile), and each profile contributes the Gaussian
    prior residuals of its own theta_j = (tau_y / tau_w,j, n, ln(K / tau_w,j)[, slip velocity / no-slip centreline
    velocity]) divided by sqrt(J), so that the prior on the fluid is counted once and not once per profile."""
    rng = rng if rng is not None else np.random.default_rng(0)
    b = bounds or dict(tau_y=(0.0, 50.0), lnK=(np.log(0.01), np.log(100.0)), n=(0.2, 1.2))
    J = len(profiles)
    umax = [max(np.max(np.abs(u)), 1e-12) for _, u, _ in profiles]
    scales = [s * prior["noise_rel"] for s in umax] if prior is not None else umax
    lo = [b["tau_y"][0], b["lnK"][0], b["n"][0]] + ([0.0] * J if slip else [])
    hi = [b["tau_y"][1], b["lnK"][1], b["n"][1]] + ([s * 3 for s in umax] if slip else [])
    lo, hi = np.array(lo), np.array(hi)
    tw_min = min(G * R / 2 for _, _, G in profiles)

    def resid(p):
        ty, lnK, n = p[:3]
        out = []
        for j, (x, u, G) in enumerate(profiles):
            ty_eff = min(ty, 0.999 * G * R / 2)  # keep every profile flowing
            um = _profile_u(x, R, G, ty_eff, lnK, n) + (p[3 + j] if slip else 0.0)
            out.append((um - u) / scales[j])
            if prior is not None:
                tw = G * R / 2
                th = [ty_eff / tw, n, lnK - np.log(tw)]
                if slip:
                    th.append(p[3 + j] / max(float(_profile_u(0.0, R, G, ty_eff, lnK, n)), 1e-300))
                out.append((np.array(th) - prior["mu"]) / prior["sd"] / np.sqrt(J))
        return np.concatenate(out)

    best = None
    t0 = time.perf_counter()
    for s in range(n_starts):
        if s == 0:
            p0 = np.array([0.5 * tw_min, 0.0, 0.5] + ([0.1 * sc for sc in umax] if slip else []))
        else:
            p0 = lo + rng.uniform(0.1, 0.9, len(lo)) * (hi - lo)
            p0[0] = rng.uniform(0, 0.9 * tw_min)
        p0 = np.clip(p0, lo + 1e-9, hi - 1e-9)
        res = least_squares(resid, p0, bounds=(lo, hi), method="trf", x_scale="jac", max_nfev=5000)
        if best is None or res.cost < best.cost:
            best = res
    p = best.x
    return dict(tau_y=float(min(p[0], 0.999 * tw_min)), K=float(np.exp(p[1])), n=float(p[2]),
                u_slip=[float(v) for v in p[3:]] if slip else [0.0] * J, cost=float(best.cost),
                rmse_rel=float(np.sqrt(np.mean(best.fun ** 2))), time_s=time.perf_counter() - t0)
