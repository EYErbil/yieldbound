"""Laminar Herschel-Bulkley flow in a square duct with power-law wall slip, by convex energy minimization.

Same geometry, scaling and discretization as src/duct.py (square of side 2a, lengths scaled by a, velocity scale
a (tau_w / K)^(1/n), mean wall shear stress tau_w = G a / 2, B = tau_y / tau_w). The wall no longer holds the fluid:
the local slip velocity follows u_s = c tau_wall^q, in dimensionless form u*_s = S (tau*_wall)^q with tau*_wall the
local wall shear stress divided by its mean. The wall stress varies along the perimeter of a duct, so the slip is not
a uniform shift of the profile as it is in a pipe.

The flow minimizes

    E(u) = int_Omega [ |grad u|^(n+1) / (n+1) + B |grad u| - 2 u ] dA + int_Gamma Psi(u) ds,
    Psi(u) = q / (q+1) * S^(-1/q) * |u|^(1 + 1/q),

whose natural boundary condition is (wall stress) = Psi'(u) = (u / S)^(1/q), i.e. the slip law. The wall nodes are
unknowns. Summing the discrete equilibrium equations over all nodes gives the global force balance exactly: the
integral of the wall stress equals the driving force, so the mean dimensionless wall stress is 1.

Discretization: P1 elements on the quarter domain [0, 1]^2 with the mesh of src/duct.py; the wall integral uses the
trapezoidal (lumped) rule, so the wall term is diagonal. On this mesh of right triangles E(|u|) <= E(u) for every
nodal vector, so the discrete minimizer satisfies u >= 0 at every node, wall included.

Regularization and continuation:
  bulk  |g| -> sqrt(|g|^2 + eps^2), eps continued 1e-1 ... 1e-4 exactly as in src/duct.py, so that S -> 0 returns
        the no-slip solution of SquareDuct;
  wall  |w|^p -> (w^2 + d^2)^(p/2) - d^p with w = u / S and p = 1 + 1/q. Psi'' is singular at u = 0 for q > 1; the
        regularized law is a linear (Navier) law for slip velocities below d * S and the power law above. d is
        continued 1e-1 ... 1e-6 together with eps.
Each level is solved by Newton's method with a backtracking line search. The Hessian is assembled directly in banded
form (bandwidth N + 2) and factorized by banded Cholesky.

Validation: tests/test_duct_slip.py.
"""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import LinAlgError, solve_banded, solveh_banded

# (eps, d) continuation levels; the eps sequence is the one of src/duct.py
LEVELS = ((1e-1, 1e-1), (3e-2, 3e-2), (1e-2, 1e-2), (3e-3, 3e-3), (1e-3, 1e-3), (3e-4, 1e-4), (1e-4, 1e-6))
WARM_LEVELS = ((1e-4, 1e-6),)
X8 = np.arange(8) / 7  # sensor positions along each line (fraction of the axis-to-wall / axis-to-corner distance)
S_MIN = 1e-12          # floor on S (S = 0 is the no-slip limit, where the wall term becomes a constraint)


class SquareDuctSlip:
    def __init__(self, N=28):
        """N: cells per side of the quarter domain. Node (i, j) at x = i/N, y = j/N has index i + (N+1) j.
        Walls at i = N and j = N; x = 0 and y = 0 are symmetry lines (natural boundary condition)."""
        self.N = N
        n1 = N + 1
        h = 1.0 / N
        self.h, self.n1, self.n_nodes = h, n1, n1 * n1
        I, J = (a.ravel() for a in np.meshgrid(np.arange(N), np.arange(N), indexing="ij"))
        a, b, c, d = I + n1 * J, I + 1 + n1 * J, I + 1 + n1 * (J + 1), I + n1 * (J + 1)
        # T1 = (a, b, c): ux = (u_b - u_a)/h, uy = (u_c - u_b)/h;  T2 = (a, c, d): ux = (u_c - u_d)/h, uy = (u_d - u_a)/h
        xp, xm = np.concatenate([b, c]), np.concatenate([a, d])
        yp, ym = np.concatenate([c, d]), np.concatenate([b, a])
        T = self.n_tri = 2 * N * N
        self.area = 0.5 * h * h
        t = np.arange(T)
        nn = self.n_nodes
        self.Dx = sp.csr_matrix((np.r_[np.full(T, 1 / h), np.full(T, -1 / h)], (np.r_[t, t], np.r_[xp, xm])), (T, nn))
        self.Dy = sp.csr_matrix((np.r_[np.full(T, 1 / h), np.full(T, -1 / h)], (np.r_[t, t], np.r_[yp, ym])), (T, nn))
        self.DxT, self.DyT = self.Dx.T.tocsr(), self.Dy.T.tocsr()
        # int phi_i dA (mass) and the load int 2 phi_i dA
        cnt = np.bincount(np.concatenate([a, b, c, a, c, d]), minlength=nn)
        self.mass = cnt * self.area / 3.0
        self.f = 2.0 * self.mass
        # wall nodes and trapezoidal weights int phi_i ds (two walls of length 1 in the quarter domain)
        w = np.zeros((n1, n1))  # w[i, j]
        w[N, :] += h
        w[N, 0] -= h / 2
        w[N, N] -= h / 2
        w[:, N] += h
        w[0, N] -= h / 2
        w[N, N] -= h / 2
        w = w.ravel(order="F")
        self.wall = np.flatnonzero(w > 0)
        self.wgt = w[self.wall]
        # banded (upper) assembly map of H = sum_t area * [a11 ex ex' + a22 ey ey' + a12 (ex ey' + ey ex')]
        bw = self.bw = n1 + 1
        P, sP, Q, sQ = (xp, xm), (1.0, -1.0), (yp, ym), (1.0, -1.0)
        rows, cols, kind, sign, tri = [], [], [], [], []
        for al in range(2):
            for be in range(2):
                for r, cc, k, s in ((P[al], P[be], 0, sP[al] * sP[be]), (Q[al], Q[be], 1, sQ[al] * sQ[be]),
                                    (P[al], Q[be], 2, sP[al] * sQ[be]), (Q[be], P[al], 2, sP[al] * sQ[be])):
                    rows.append(r), cols.append(cc), kind.append(np.full(T, k)), sign.append(np.full(T, s)), tri.append(t)
        rows, cols, kind, sign, tri = (np.concatenate(v) for v in (rows, cols, kind, sign, tri))
        keep = rows <= cols
        self._flat = ((bw + rows - cols) * nn + cols)[keep]
        self._kt = (kind * T + tri)[keep]
        self._sign = sign[keep] * (self.area / h ** 2)
        self._diag = bw * nn + self.wall  # flat positions of the wall diagonal entries
        self._newt = None

    # ------------------------------------------------------------------------------------------------------
    def _wall(self, uw, S, q, d):
        """Wall energy, wall stress Psi'(u) and Psi''(u) at the wall nodes (regularized law)."""
        p = 1.0 + 1.0 / q
        w = uw / S
        r = w * w + d * d
        Psi = S / p * (r ** (0.5 * p) - d ** p)
        tau = w * r ** (0.5 * p - 1.0)
        d2 = r ** (0.5 * p - 2.0) * ((p - 1.0) * w * w + d * d) / S
        return Psi, tau, d2

    def energy(self, u, B, n, S, q, eps, d):
        gx, gy = self.Dx @ u, self.Dy @ u
        s = gx * gx + gy * gy + eps * eps
        Psi = self._wall(u[self.wall], S, q, d)[0]
        return self.area * (s ** ((n + 1) / 2) / (n + 1) + B * np.sqrt(s)).sum() - self.f @ u + self.wgt @ Psi

    def _factor_solve(self, coef, wall_d2, rhs):
        nn, bw = self.n_nodes, self.bw
        ab = np.bincount(self._flat, weights=self._sign * coef[self._kt], minlength=(bw + 1) * nn)
        ab[self._diag] += self.wgt * wall_d2
        ab = ab.reshape(bw + 1, nn)
        try:
            return solveh_banded(ab, rhs, lower=False, check_finite=False)
        except LinAlgError:  # loss of definiteness by round-off: banded LU of the same matrix
            full = np.zeros((2 * bw + 1, nn))
            full[:bw + 1] = ab
            for k in range(1, bw + 1):
                full[bw + k, :nn - k] = ab[bw - k, k:]
            return solve_banded((bw, bw), full, rhs, check_finite=False)

    def newtonian(self):
        """Newtonian no-slip field (wall nodes held at zero by a penalty); used for initial guesses."""
        if self._newt is None:
            T = self.n_tri
            coef = np.concatenate([np.ones(T), np.ones(T), np.zeros(T)])
            self._newt = self._factor_solve(coef, np.full(len(self.wall), 1e14), self.f)
            self._newt[self.wall] = 0.0
        return self._newt

    def solve(self, B, n, S, q, u0=None, levels=LEVELS, tol=1e-13, tol_inner=1e-7, max_newton=100, info=None):
        """Minimize E for (B, n, S, q). Returns the nodal velocity (dimensionless) on all (N+1)^2 nodes.

        u0: initial guess (a converged field at nearby parameters, with levels=WARM_LEVELS, gives a warm start).
        tol: Newton decrement relative to the work of the load at the last level; tol_inner at the earlier levels.
        info: optional dict that receives the number of Newton iterations and whether every level converged."""
        S = max(float(S), S_MIN)
        if u0 is None:
            u = 0.5 * self.newtonian() + S
        else:
            u = np.array(u0, dtype=float)
        A, wall, wgt, f = self.area, self.wall, self.wgt, self.f
        n_it, converged = 0, True
        for lev, (eps, d) in enumerate(levels):
            rtol = tol if lev == len(levels) - 1 else tol_inner
            done = False
            for _ in range(max_newton):
                gx, gy = self.Dx @ u, self.Dy @ u
                s = gx * gx + gy * gy + eps * eps
                sq = np.sqrt(s)
                Psi, tau, w2 = self._wall(u[wall], S, q, d)
                E = A * (s ** ((n + 1) / 2) / (n + 1) + B * sq).sum() - f @ u + wgt @ Psi
                d1 = 0.5 * s ** ((n - 1) / 2) + 0.5 * B / sq                       # psi'(s)
                d2 = 0.25 * (n - 1) * s ** ((n - 3) / 2) - 0.25 * B / (s * sq)     # psi''(s)
                grad = self.DxT @ (A * 2 * d1 * gx) + self.DyT @ (A * 2 * d1 * gy) - f
                grad[wall] += wgt * tau
                coef = np.concatenate([2 * d1 + 4 * d2 * gx * gx, 2 * d1 + 4 * d2 * gy * gy, 4 * d2 * gx * gy])
                du = self._factor_solve(coef, w2, -grad)
                dec = -grad @ du
                n_it += 1
                scale = f @ np.abs(u) + 1e-300
                if dec <= rtol * scale:
                    if dec > 0:
                        un = u + du
                        if self.energy(un, B, n, S, q, eps, d) <= E:
                            u = un
                    done = True
                    break
                t = 1.0
                while t > 1e-10:
                    if self.energy(u + t * du, B, n, S, q, eps, d) <= E - 0.25 * t * dec:
                        break
                    t *= 0.5
                u = u + t * du
            converged = converged and done
        if info is not None:
            info["newton"], info["converged"] = n_it, converged
        return np.maximum(u, 0.0)

    # ------------------------------------------------------------------------------------------------------
    def field(self, u):
        """Nodal field F[i, j] at x = i/N, y = j/N (wall values included)."""
        return np.asarray(u).reshape(self.n1, self.n1, order="F")

    def midplane(self, u, x=X8):
        """u*(x, 0) from the axis (x = 0) to the middle of the wall (x = 1)."""
        return np.interp(x, np.linspace(0, 1, self.n1), self.field(u)[:, 0])

    def diagonal(self, u, x=X8):
        """u*(x, x) from the axis (x = 0) to the corner (x = 1); the diagonal is a line of mesh edges."""
        return np.interp(x, np.linspace(0, 1, self.n1), np.diagonal(self.field(u)))

    def measure(self, u):
        """The 16 measured velocities: 8 on the mid-plane (axis to wall), then 8 on the diagonal (axis to corner)."""
        return np.concatenate([self.midplane(u), self.diagonal(u)])

    def flow_rate(self, u):
        """Q* = int over the full square [-1, 1]^2 of u* (= 4 x quarter)."""
        return 4.0 * float(self.mass @ u)

    def wall_stress(self, u, S, q):
        """Local wall stress from the slip law, (u / S)^(1/q), at the wall nodes (self.wall)."""
        return (np.maximum(u[self.wall], 0.0) / max(float(S), S_MIN)) ** (1.0 / q)

    def mean_wall_stress(self, u, S, q):
        """Wall average of the local wall stress; 1 by the global force balance."""
        return float(self.wgt @ self.wall_stress(u, S, q)) / float(self.wgt.sum())

    def wall_mean(self, u):
        """Wall average of the slip velocity."""
        return float(self.wgt @ u[self.wall]) / float(self.wgt.sum())
