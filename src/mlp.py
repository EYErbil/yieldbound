"""Small NumPy MLP (hand-written backprop, Adam) for amortized inverse rheology.

Why NumPy: PyTorch could not be installed in the build sandbox (package index blocked).
A 2x64 SiLU MLP is small enough that explicit gradients are simple; they are verified
against finite differences in tests/test_mlp.py.

Model:  features f -> MLP -> z (3) -> theta = lo + (hi - lo) * sigmoid(z),
theta = (beta, n, kappa) inside the same admissible box used by NLS.

Losses (per batch, averaged over samples):
  L_param = mean_j ((theta_hat_j - theta_j) / s_j)^2,   s_j = train-set std of theta_j
  L_phys  = mean_i ((v_HB(x_i; theta_hat) - v_obs_i) / a_obs)^2,  v = u/R, a_obs = max_i |v_obs_i|
  L_total = L_param + lambda * L_phys
"""
import numpy as np

from src.models import get_spec


def silu(a):
    s = 1.0 / (1.0 + np.exp(-a))
    return a * s, s


def features(x, u_obs, R):
    """Observed-data-only features: normalized shape (m) + log observed magnitude (1).

    a_obs = max_i |u_i/R| uses the NOISY observation only (no hidden clean amplitude).
    """
    v = np.asarray(u_obs, dtype=float) / np.asarray(R, dtype=float).reshape(-1, 1)
    a = np.max(np.abs(v), axis=1, keepdims=True)
    a = np.maximum(a, 1e-12)
    return np.concatenate([v / a, np.log(a)], axis=1), v, a[:, 0]


def features_bulk(x, u_obs, R, U, G, rho):
    """Bulk-velocity inputs: {r_i/R, u_i/U}_i plus U, R, G, rho (log for the positive scales).

    U is the bulk velocity from a flow-rate measurement (known operating condition), not reconstructed
    from the sensors. Returns (X, v, a) with v = u/R and a = U/R (the physics-loss scale: residual / U).
    """
    u = np.asarray(u_obs, dtype=float)
    B, m = u.shape
    R = np.asarray(R, dtype=float).reshape(-1, 1)
    U = np.asarray(U, dtype=float).reshape(-1, 1)
    G = np.asarray(G, dtype=float).reshape(-1, 1)
    rho = np.broadcast_to(np.asarray(rho, dtype=float).reshape(-1, 1), (B, 1))
    X = np.concatenate([np.broadcast_to(np.asarray(x, float)[None, :], (B, m)), u / U,
                        np.log(U), np.log(R), np.log(G), rho], axis=1)
    return X, u / R, (U / R)[:, 0]


class Standardizer:
    def __init__(self, X):
        self.mu = X.mean(0)
        self.sd = X.std(0) + 1e-8

    def __call__(self, X):
        return (X - self.mu) / self.sd

    def state(self):
        return dict(mu=self.mu, sd=self.sd)


class MLP:
    def __init__(self, n_in, hidden, lo, hi, rng):
        sizes = [n_in, *hidden, len(lo)]
        self.W, self.b = [], []
        for a, b in zip(sizes[:-1], sizes[1:]):
            lim = np.sqrt(6.0 / (a + b))  # Glorot uniform
            self.W.append(rng.uniform(-lim, lim, (a, b)))
            self.b.append(np.zeros(b))
        self.lo, self.hi = np.asarray(lo, float), np.asarray(hi, float)

    # ---- forward / backward -------------------------------------------------
    def forward(self, X):
        cache = {"h": [X], "a": [], "s": []}
        h = X
        for k, (W, b) in enumerate(zip(self.W, self.b)):
            a = h @ W + b
            if k < len(self.W) - 1:
                h, s = silu(a)
                cache["a"].append(a)
                cache["s"].append(s)
            else:
                h = a
            cache["h"].append(h)
        z = h
        sig = 1.0 / (1.0 + np.exp(-z))
        theta = self.lo + (self.hi - self.lo) * sig
        cache["sig"] = sig
        return theta, cache

    def backward(self, dtheta, cache):
        """Gradients of a scalar loss given dL/dtheta (already averaged over the batch)."""
        sig = cache["sig"]
        g = dtheta * (self.hi - self.lo) * sig * (1.0 - sig)
        gW, gb = [None] * len(self.W), [None] * len(self.b)
        for k in range(len(self.W) - 1, -1, -1):
            h_prev = cache["h"][k]
            gW[k] = h_prev.T @ g
            gb[k] = g.sum(0)
            if k > 0:
                g = g @ self.W[k].T
                a, s = cache["a"][k - 1], cache["s"][k - 1]
                g = g * (s * (1.0 + a * (1.0 - s)))
        return gW, gb

    def params(self):
        return self.W + self.b

    def get_state(self):
        return [p.copy() for p in self.params()]

    def set_state(self, state):
        nW = len(self.W)
        self.W = [p.copy() for p in state[:nW]]
        self.b = [p.copy() for p in state[nW:]]


def loss_and_grad_theta(theta_hat, theta_true, theta_sd, x, v_obs, a_obs, lam, model="noslip"):
    """Return (L_total, L_param, L_phys, dL/dtheta_hat), batch-averaged."""
    B, P = theta_hat.shape
    d = (theta_hat - theta_true) / theta_sd
    L_param = np.mean(np.sum(d ** 2, axis=1) / P)
    g = 2.0 * d / theta_sd / P / B
    L_phys = 0.0
    if lam > 0:
        v, J = get_spec(model)["fn"](x, theta_hat)
        r = (v - v_obs) / a_obs[:, None]
        m = x.shape[0]
        L_phys = np.mean(np.sum(r ** 2, axis=1) / m)
        w = 2.0 * r / a_obs[:, None] / m / B
        g = g + lam * np.einsum("bm,bmp->bp", w, J)
    return L_param + lam * L_phys, L_param, L_phys, g


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, weight_decay=0.0):
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, weight_decay
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            if self.wd:
                g = g + self.wd * p
            self.m[i] = self.b1 * self.m[i] + (1 - self.b1) * g
            self.v[i] = self.b2 * self.v[i] + (1 - self.b2) * g * g
            mh = self.m[i] / (1 - self.b1 ** self.t)
            vh = self.v[i] / (1 - self.b2 ** self.t)
            p -= self.lr * mh / (np.sqrt(vh) + self.eps)
