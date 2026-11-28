"""The one-call estimator of src/estimate.py on a simulated profile with wall slip."""
import numpy as np

from src import physics as ph
from src.consistency_check import X8
from src.estimate import estimate
from src.metrics import flow_curve_log_rms


def test_estimate_recovers_a_simulated_flow_curve():
    R, tw = 0.0075, 5.0
    ty, K, n = 1.5, 1.2, 0.5
    u = ph.hb_velocity_slip(X8 * R, ty, K, n, R, 2 * tw / R, u_slip=0.004)
    u = u + np.random.default_rng(1).normal(0.0, 0.01 * u[0], 8)
    out = estimate(u, R, tw, slip=True, refine=True)
    for key in ("network", "map_fit"):
        e = flow_curve_log_rms(out[key]["tau_y"], out[key]["K"], out[key]["n"], ty, K, n, tw)[0]
        assert e < 0.10, (key, e)
    assert not out["alarm"] and out["misfit"] < out["alarm_level"]
    # the same profile given to the network trained without slip raises the alarm
    assert estimate(u, R, tw, slip=False)["alarm"]
