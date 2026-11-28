"""Square-duct solver with power-law wall slip (src/duct_slip.py): validation.

python -m tests.test_duct_slip     prints the numbers behind the assertions.
"""
import numpy as np

from src.duct import SquareDuct
from src.duct_slip import LEVELS, SquareDuctSlip

_D = {}


def _duct(N):
    if N not in _D:
        _D[N] = SquareDuctSlip(N)
    return _D[N]


def _uc0(B, n):
    """No-slip centreline velocity from the slip solver itself (S -> 0); the tests do not need the stored table."""
    d = _duct(28)
    return d.solve(B, n, 0.0, 1.0)[0]


def numbers_noslip_limit():
    """(a) phi -> 0: largest nodal difference to SquareDuct, relative to the centreline velocity."""
    d, d0 = _duct(28), SquareDuct(28)
    out = []
    for B, n in ((0.0, 1.0), (0.3, 0.5), (0.6, 0.4)):
        F0 = d0.field(d0.solve(B, n))
        row = dict(B=B, n=n)
        for phi in (1e-9, 1e-3):
            F = d.field(d.solve(B, n, phi * F0[0, 0], 2.0))
            row[f"phi={phi:g}"] = float(np.abs(F - F0).max() / F0[0, 0])
        out.append(row)
    return out


def test_noslip_limit_reproduces_square_duct():
    for row in numbers_noslip_limit():
        assert row["phi=1e-09"] < 1e-6, row
        assert row["phi=0.001"] < 5e-3, row  # the difference is of the order of phi


def numbers_force_balance():
    """(b) mean dimensionless wall stress minus 1: with the regularized wall law used by the solver (an identity of
    the converged discrete equations) and with the power law (u / S)^(1/q) itself."""
    d = _duct(28)
    out = []
    for B, n, phi, q in ((0.3, 0.5, 1.0, 2.0), (0.6, 0.4, 2.0, 3.5), (0.2, 0.6, 0.3, 1.0), (0.8, 0.4, 0.05, 3.5)):
        S = phi * _uc0(B, n)
        info = {}
        u = d.solve(B, n, S, q, info=info)
        tau_reg = d._wall(u[d.wall], S, q, LEVELS[-1][1])[1]
        out.append(dict(B=B, n=n, phi=phi, q=q, converged=info["converged"],
                        regularized=float(d.wgt @ tau_reg / d.wgt.sum() - 1.0),
                        power_law=d.mean_wall_stress(u, S, q) - 1.0, u_min=float(u.min())))
    return out


def test_global_force_balance():
    for row in numbers_force_balance():
        assert row["converged"], row
        assert abs(row["regularized"]) < 1e-9, row
        assert abs(row["power_law"]) < 1e-7, row
        assert row["u_min"] >= 0.0, row


def numbers_large_slip():
    """(c) strong slip: the velocity tends to the uniform value S (slip velocity at the mean wall stress, 1)."""
    d = _duct(28)
    out = []
    for B, n, q in ((0.0, 1.0, 1.0), (0.3, 0.5, 1.0), (0.3, 0.5, 3.0)):
        uc0 = _uc0(B, n)
        for phi in (20.0, 200.0):
            S = phi * uc0
            u = d.solve(B, n, S, q)
            out.append(dict(B=B, n=n, q=q, phi=phi, wall_mean_over_S=d.wall_mean(u) / S - 1.0,
                            max_dev=float(np.abs(u / S - 1.0).max()), spread=float((u.max() - u.min()) / S)))
    return out


def test_large_linear_slip_gives_uniform_slip_velocity():
    rows = numbers_large_slip()
    for row in rows:
        if row["q"] == 1.0:  # linear law: the wall average of the slip velocity is S times the mean wall stress
            assert abs(row["wall_mean_over_S"]) < 1e-9, row
        else:
            assert abs(row["wall_mean_over_S"]) < 1e-2 / row["phi"], row
        assert row["max_dev"] < 2.0 / row["phi"], row      # the velocity is S to within O(S / phi)
        assert row["spread"] < 4.0 / row["phi"], row
    for a, b in zip(rows[0::2], rows[1::2]):               # and the departure from uniform decays as 1 / phi
        assert 0.08 < b["spread"] / a["spread"] < 0.125, (a, b)


CASES_MESH = ((0.3, 0.5, 1.0, 2.0), (0.2, 0.6, 0.3, 1.0), (0.6, 0.4, 2.0, 3.5))


def numbers_mesh(cases=CASES_MESH, meshes=(28, 42)):
    """(d) largest change of the 16 measured velocities between two meshes, relative to the centreline velocity."""
    out = []
    for B, n, phi, q in cases:
        S = phi * _uc0(B, n)
        m = [_duct(N).measure(_duct(N).solve(B, n, S, q)) for N in meshes]
        out.append(dict(B=B, n=n, phi=phi, q=q, change=float(np.abs(m[0] - m[1]).max() / m[1][0])))
    return out


def test_mesh_refinement_changes_measurements_little():
    for row in numbers_mesh():
        assert row["change"] < 3e-3, row


def test_symmetry_and_wall_slip_pattern():
    d = _duct(28)
    S = 1.0 * _uc0(0.4, 0.5)
    u = d.solve(0.4, 0.5, S, 2.5)
    F = d.field(u)
    assert np.max(np.abs(F - F.T)) < 1e-9 * F.max()
    m = d.measure(u)
    assert m[0] == m[8] == F[0, 0]
    assert m[7] == F[-1, 0] and m[15] == F[-1, -1]
    assert m[7] > m[15] > 0.0          # slip is largest at the middle of the wall and smallest in the corner
    # and decreases along the wall. The first interval is left out: the node where the wall meets the symmetry line
    # belongs to a single triangle and its value is low by a few 1e-4 of the local value on this mesh (it converges).
    assert np.all(np.diff(F[-1, 1:]) < 0.0)
    assert abs(F[-1, 0] / F[-1, 1] - 1.0) < 2e-3


def test_warm_start_returns_the_same_solution():
    from src.duct_slip import WARM_LEVELS
    d = _duct(28)
    uc0 = _uc0(0.5, 0.45)
    cold = d.solve(0.5, 0.45, 0.8 * uc0, 2.0)
    near = d.solve(0.49, 0.46, 0.85 * uc0, 2.1)
    warm = d.solve(0.5, 0.45, 0.8 * uc0, 2.0, u0=near, levels=WARM_LEVELS)
    assert np.abs(warm - cold).max() < 1e-7 * cold[0]


if __name__ == "__main__":
    for name, fn in (("(a) no-slip limit", numbers_noslip_limit), ("(b) force balance", numbers_force_balance),
                     ("(c) large slip", numbers_large_slip), ("(d) mesh 28 vs 42", numbers_mesh)):
        print(name)
        for row in fn():
            print("  ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in row.items()})
