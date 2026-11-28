"""Laminar Herschel-Bulkley flow in a square duct (no closed form), by convex energy minimization.

Square duct of side 2a, fully developed axial flow u(x, y) under a pressure gradient G. Mean wall shear stress
tau_w = G a / 2 (force balance on the cross-section). With the velocity scale a (tau_w / K)^(1/n) and lengths scaled
by a, the dimensionless velocity u* minimizes the convex energy (Mosolov-Miasnikov variational principle)

    E(u) = int_Omega [ |grad u|^(n+1) / (n+1) + B |grad u| - 2 u ] dA,     u = 0 on the walls,

with B = tau_y / tau_w. The minimizer is the exact Herschel-Bulkley flow, including the central plug and the
unyielded (stagnant) zones in the corners. u* depends on (B, n) only, and the physical velocity is
u = a exp(-kappa / n) u*, kappa = ln(K / tau_w), as in the pipe.

Discretization: P1 finite elements on the quarter domain [0, 1]^2 (symmetry is a natural boundary condition),
each grid cell split into two triangles along the diagonal parallel to x = y, so the mesh keeps the symmetry of the
square. The non-smooth |g| is regularized as sqrt(|g|^2 + eps^2), and eps is continued from 1e-1 to 1e-4 with Newton
iterations (sparse Hessian, backtracking line search) at each level.

Validation (tests/test_duct.py): Newtonian flow rate against the series solution, and the Bingham stopping limit
B_c = 2 / h, where h is the Cheeger constant of the square (flow stops for tau_y >= G / h).
"""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

EPS_LEVELS = (1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4)


class SquareDuct:
    def __init__(self, N=28):
        """N: cells per side of the quarter domain. Nodes (i, j), x = i/N, y = j/N; u = 0 at i = N or j = N."""
        self.N = N
        h = 1.0 / N
        idx = -np.ones((N + 1, N + 1), dtype=int)
        k = 0
        for j in range(N):
            for i in range(N):
                idx[i, j] = k
                k += 1
        self.idx, self.n_unk, self.h = idx, k, h
        rows_x, cols_x, vals_x, rows_y, cols_y, vals_y = [], [], [], [], [], []
        t = 0

        def add(rows, cols, vals, node, coef):
            if idx[node] >= 0:
                rows.append(t), cols.append(idx[node]), vals.append(coef)

        for j in range(N):
            for i in range(N):
                a, b, c, d = (i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)
                # T1 = (a, b, c): ux = (u_b - u_a)/h, uy = (u_c - u_b)/h
                add(rows_x, cols_x, vals_x, b, 1 / h), add(rows_x, cols_x, vals_x, a, -1 / h)
                add(rows_y, cols_y, vals_y, c, 1 / h), add(rows_y, cols_y, vals_y, b, -1 / h)
                t += 1
                # T2 = (a, c, d): ux = (u_c - u_d)/h, uy = (u_d - u_a)/h
                add(rows_x, cols_x, vals_x, c, 1 / h), add(rows_x, cols_x, vals_x, d, -1 / h)
                add(rows_y, cols_y, vals_y, d, 1 / h), add(rows_y, cols_y, vals_y, a, -1 / h)
                t += 1
        self.n_tri = t
        self.Dx = sp.csr_matrix((vals_x, (rows_x, cols_x)), shape=(t, k))
        self.Dy = sp.csr_matrix((vals_y, (rows_y, cols_y)), shape=(t, k))
        self.area = 0.5 * h * h
        # load vector: int 2 phi_i dA = 2 * (sum of areas of triangles touching node i) / 3
        f = np.zeros(k)
        for j in range(N):
            for i in range(N):
                for tri in (((i, j), (i + 1, j), (i + 1, j + 1)), ((i, j), (i + 1, j + 1), (i, j + 1))):
                    for node in tri:
                        if idx[node] >= 0:
                            f[idx[node]] += 2.0 * self.area / 3.0
        self.f = f
        self.mass = f / 2.0  # int phi_i dA, for flow rates

    # ------------------------------------------------------------------------------------------------------
    def _energy_parts(self, u, B, n, eps):
        gx, gy = self.Dx @ u, self.Dy @ u
        s = gx * gx + gy * gy + eps * eps
        sq = np.sqrt(s)
        psi = s ** ((n + 1) / 2) / (n + 1) + B * sq
        E = self.area * psi.sum() - self.f @ u
        d1 = 0.5 * s ** ((n - 1) / 2) + 0.5 * B / sq  # psi'(s)
        return E, gx, gy, s, sq, d1

    def energy(self, u, B, n, eps):
        return self._energy_parts(u, B, n, eps)[0]

    def solve(self, B, n, u0=None, eps_levels=EPS_LEVELS, tol=1e-10, max_newton=60):
        """Minimize E for (B, n). Returns the nodal velocity on the unknown nodes (dimensionless)."""
        u = self.newtonian() * 0.5 if u0 is None else np.array(u0, dtype=float)
        A = self.area
        for eps in eps_levels:
            for _ in range(max_newton):
                E, gx, gy, s, sq, d1 = self._energy_parts(u, B, n, eps)
                d2 = 0.25 * (n - 1) * s ** ((n - 3) / 2) - 0.25 * B / (s * sq)  # psi''(s)
                grad = self.Dx.T @ (A * 2 * d1 * gx) + self.Dy.T @ (A * 2 * d1 * gy) - self.f
                a11 = A * (2 * d1 + 4 * d2 * gx * gx)
                a22 = A * (2 * d1 + 4 * d2 * gy * gy)
                a12 = A * (4 * d2 * gx * gy)
                H = (self.Dx.T @ sp.diags(a11) @ self.Dx + self.Dy.T @ sp.diags(a22) @ self.Dy
                     + self.Dx.T @ sp.diags(a12) @ self.Dy + self.Dy.T @ sp.diags(a12) @ self.Dx)
                du = spsolve(H.tocsc(), -grad)
                dec = -grad @ du
                if dec < tol * max(1.0, abs(E)):
                    break
                t = 1.0
                while t > 1e-8:
                    if self.energy(u + t * du, B, n, eps) <= E - 0.25 * t * dec:
                        break
                    t *= 0.5
                u = u + t * du
        return u

    def newtonian(self):
        L = self.Dx.T @ sp.diags(np.full(self.n_tri, self.area)) @ self.Dx + \
            self.Dy.T @ sp.diags(np.full(self.n_tri, self.area)) @ self.Dy
        return spsolve(L.tocsc(), self.f)

    # ------------------------------------------------------------------------------------------------------
    def field(self, u):
        """Nodal field on the full (N+1)^2 quarter grid, zeros on the walls; F[i, j] at x = i/N, y = j/N."""
        F = np.zeros((self.N + 1, self.N + 1))
        m = self.idx >= 0
        F[m] = u[self.idx[m]]
        return F

    def midplane(self, u, x):
        """u*(x, 0) on the mid-plane from the axis (x = 0) to the wall (x = 1), linear interpolation."""
        F = self.field(u)
        return np.interp(x, np.linspace(0, 1, self.N + 1), F[:, 0])

    def flow_rate(self, u):
        """Q* = int over the full square [-1, 1]^2 of u* (= 4 x quarter)."""
        return 4.0 * float(self.mass @ u)


def newtonian_series_Q(n_terms=200):
    """Q* for -lap u = 2 on [-1, 1]^2 (series solution): Q = 2 (4/3) [1 - 192/pi^5 sum_{k odd} tanh(k pi/2)/k^5]."""
    k = np.arange(1, 2 * n_terms, 2)
    return 2.0 * 4.0 / 3.0 * (1.0 - 192.0 / np.pi ** 5 * np.sum(np.tanh(k * np.pi / 2) / k ** 5))


def bingham_stopping_limit():
    """B_c = tau_y,c / tau_w: flow stops for tau_y >= G / h, h = Cheeger constant of the square of side 2,
    h = (4 - pi) / (2 (2 - sqrt(pi))); tau_w = G a / 2 with a = 1 -> B_c = 2 / h."""
    h = (4.0 - np.pi) / (2.0 * (2.0 - np.sqrt(np.pi)))
    return 2.0 / h
