"""Checks behind the slip-removal test and the identifiability analysis."""
import numpy as np

from src.consistency_check import relative_misfit
from src.identifiability import crlb
from src.models import v_noslip, v_slip


def test_subtracting_wall_velocity_removes_uniform_slip_exactly():
    x = np.linspace(0, 1, 9)
    th = np.array([[0.3, 0.55, -1.2]])
    for phi in (0.0, 0.4, 1.7):
        v, _ = v_slip(x, np.c_[th, [[phi]]])
        v_ns, _ = v_noslip(x, th)
        assert np.allclose(v[0] - v[0, -1], v_ns[0], rtol=0, atol=1e-12)


def test_crlb_more_sensors_help_and_flow_curve_beats_tau_y():
    a, b = crlb(0.3, 0.55, 6), crlb(0.3, 0.55, 12)
    assert b["sd_beta"] < a["sd_beta"] and b["flowcurve_sd"] < a["flowcurve_sd"]
    small = crlb(0.1, 0.55, 8)
    assert small["flowcurve_sd"] < 0.3 * small["tau_y_rel_sd"]


def test_crlb_flags_unidentifiable_large_plug():
    assert crlb(0.85, 0.55, 6)["identifiable"] is False
    assert crlb(0.3, 0.55, 6)["identifiable"] is True


def test_systematic_departure_shift_is_sqrt_m_times_the_bound_and_does_not_fall_with_m():
    """A systematic departure of the least favourable shape shifts the linearized fit by sqrt(m) x the Cramer-Rao bound
    (Cauchy-Schwarz), and an actual refit moves the yield stress by tens of percent with 8 points and with 96."""
    from src.identifiability import worst_shift
    refit = {}
    for m in (8, 96):
        bound = crlb(0.3, 0.55, m, noise=0.01, layout="uniform", noise_ref="uc")["tau_y_rel_sd"]
        lin, refit[m] = worst_shift(0.3, 0.55, m, departure=0.01)
        assert abs(lin - np.sqrt(m) * bound) < 1e-6 * lin
        assert worst_shift(0.3, 0.55, m, departure=0.01, sign=-1.0)[1] < -0.999      # the plug is fitted away
    assert 0.3 < refit[96] < refit[8] < 0.6 and refit[8] - refit[96] < 0.02


def test_crlb_independent_of_stress_scale():
    a, b = crlb(0.4, 0.5, 8, kappa=-3.0), crlb(0.4, 0.5, 8, kappa=1.0)
    assert np.isclose(a["sd_beta"], b["sd_beta"], rtol=1e-6) and np.isclose(a["sd_n"], b["sd_n"], rtol=1e-6)


def test_consistency_misfit_zero_at_truth_and_large_under_misspecification():
    x = np.arange(8) / 7
    th = np.array([[0.3, 0.55, -1.2]])
    v, _ = v_noslip(x, th)
    assert relative_misfit(x, v, th, "noslip")[0] < 1e-12
    v_s, _ = v_slip(x, np.c_[th, [[0.5]]])
    assert relative_misfit(x, v_s, np.c_[th, [[0.5]]], "slip")[0] < 1e-12
    assert relative_misfit(x, v_s, th, "noslip")[0] > 0.2  # slip data, no-slip explanation at the true rheology


def test_detector_auc_and_prior_draws():
    from src.bayes_reference import draw_prior
    from src.config import load_config
    from src.detector_check import auc
    assert auc(np.array([0.0, 1.0]), np.array([2.0, 3.0])) == 1.0
    assert auc(np.array([2.0, 3.0]), np.array([0.0, 1.0])) == 0.0
    cfg = load_config("configs/conf_noslip.yaml")
    th, vc = draw_prior(cfg, 2000, np.random.default_rng(0))
    assert th.shape == (2000, 4) and np.all((th[:, 0] >= 0.05) & (th[:, 0] <= 0.85))
    assert np.all((th[:, 1] >= 0.36) & (th[:, 1] <= 0.70)) and np.all(th[:, 3] == 0)
    R = cfg["geometry"]["R"]
    assert np.all((vc * R >= 1e-3) & (vc * R <= 1.0))  # measurability filter of the generator


def test_flow_curve_distance_to_posterior_mean():
    import pandas as pd
    from src.bayes_agreement import flow_curve_distance
    true = pd.DataFrame(dict(tau_y=[1.0, 0.5], K=[0.8, 1.2], n=[0.5, 0.6], tau_w=[4.0, 5.0]))
    th = np.c_[true.tau_y / true.tau_w, true.n, np.log(true.K / true.tau_w)]
    assert np.allclose(flow_curve_distance(th, th, true), 0.0)
    th2 = th.copy()
    th2[:, 2] += np.log(1.1)  # K 10 % higher: stress higher by less than 10 % because of the yield stress
    d = flow_curve_distance(th2, th, true)
    assert np.all((d > 0.0) & (d < np.log(1.1)))


def test_garciablanco_two_half_sampling():
    import pandas as pd
    from src.ingest_garciablanco import sample_sym
    x = np.linspace(0.0, 0.95, 40)
    u = 1.0 - x ** 2
    d = pd.concat([pd.DataFrame(dict(x=x, side=s, u_m_per_s=u + 0.01 * s)) for s in (-1, 1)], ignore_index=True)
    xs = np.arange(8) / 7
    v, beyond, half_diff = sample_sym(d, xs)
    assert np.allclose(v[:-1], 1.0 - xs[:-1] ** 2, atol=2e-3)  # halves averaged, offsets cancel
    assert beyond[-1] and not beyond[:-1].any()  # only the wall point is extrapolated
    assert 0.0 <= v[-1] < 0.05 and np.allclose(half_diff[:-1], 0.01)


def test_where_label_inside_and_outside():
    import pandas as pd
    from src.config import load_config
    from src.generalization import where_label
    cfg = load_config("configs/conf_noslip.yaml")
    c = pd.DataFrame(dict(n=[0.5, 0.9, 0.5], beta=[0.3, 0.3, 0.3], phi=0.0, u_center=[0.05, 0.05, 3.0],
                          kappa=[np.log(1.0 * 0.3 / 1.0)] * 3))
    assert list(where_label(c, cfg)) == ["inside", "shape outside", "scale outside"]


def test_uq_cholesky_nll_gradient():
    from src.uq import nll_grad
    rng = np.random.default_rng(0)
    out, d = rng.normal(0, 0.5, (4, 6)), rng.normal(0, 1, (4, 3))
    loss, g = nll_grad(out, d)
    num = np.zeros_like(out)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            o2 = out.copy()
            o2[i, j] += 1e-6
            num[i, j] = (nll_grad(o2, d)[0] - loss) / 1e-6
    assert np.abs(num - g).max() < 1e-4


def test_multi_profile_fisher_pools_information():
    from src.multi_profile import fisher_physical
    F1 = fisher_physical(1.0, 1.0, 0.5, [1 / 0.3])
    F2 = fisher_physical(1.0, 1.0, 0.5, [1 / 0.3, 1 / 0.1])
    c1, c2 = np.linalg.pinv(F1)[0, 0], np.linalg.pinv(F2)[0, 0]
    assert c2 < c1  # a second pressure gradient tightens the yield-stress bound


def test_layout_bound_matches_identifiability_module():
    """The per-condition flow-curve bound of the placement study equals crlb() for the paper's layout, and the
    wall-concentrated layout loses information about small plugs."""
    import pandas as pd
    from src.layout_study import LAYOUTS, flow_curve_bound
    from src.metrics import wall_shear_rate  # noqa: F401  (used inside flow_curve_bound)
    for beta, n in ((0.1, 0.63), (0.4, 0.5)):
        tw, K = 2.0, 0.8
        c = pd.Series(dict(beta=beta, n=n, kappa=np.log(K / tw), tau_y=beta * tw, K=K, tau_w=tw))
        ref = crlb(beta, n, 8, noise=0.01, layout="uniform", noise_ref="uc", kappa=c.kappa)["flowcurve_sd"]
        assert np.isclose(flow_curve_bound(LAYOUTS["uniform"], c, "noslip"), ref, rtol=1e-6)
    c = pd.Series(dict(beta=0.08, n=0.5, kappa=np.log(0.4), tau_y=0.16, K=0.8, tau_w=2.0))
    assert flow_curve_bound(LAYOUTS["wall"], c, "noslip") > 3 * flow_curve_bound(LAYOUTS["uniform"], c, "noslip")


def test_yield_summary_separates_reading_scatter_from_scatter_between_profiles():
    """yield_summary() on a made-up fluid: two profiles whose estimates differ by 1.0, each perturbed with a
    standard deviation of 0.1. The summary must return both numbers and the estimate of the unperturbed profile."""
    import pandas as pd
    from src.sensitivity import yield_summary
    rng = np.random.default_rng(0)
    rows = []
    for pid, centre in (("a", 0.5), ("b", 1.5)):
        rows.append(dict(lab="lab", material_id="X", profile_id=pid, draw=-1, ratio=centre))
        rows += [dict(lab="lab", material_id="X", profile_id=pid, draw=d, ratio=centre + 0.1 * z)
                 for d, z in enumerate(rng.standard_normal(400))]
    per, by = yield_summary(pd.DataFrame(rows))
    assert sorted(per.as_digitized.round(6)) == [0.5, 1.5]
    row = by.set_index("material_id").loc["X"]
    assert abs(row.sd_from_digitization - 0.1) < 0.01
    assert abs(row.sd_between_profiles - np.std([0.5, 1.5], ddof=1)) < 1e-9 and abs(row.range_as_digitized - 1.0) < 1e-9
