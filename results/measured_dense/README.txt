Measured profiles at the resolution of the digitized data. Written by python -m src.measured_dense.

Inputs (column "input")
  m8      eight equally spaced points; values copied from results/measured/per_profile.csv and, for the no-slip
          posterior, results/bayes_measured/per_profile.csv (by_fluid.csv only, see its column "source")
  m24     24 equally spaced points from the axis to the wall, linear interpolation with the interpolator of the m = 8
          analysis (src.expert_checks.measured); all 35 profiles
  m48     48 equally spaced points, same interpolator; data set A only
  native  the digitized points, no interpolation; fits only. A: the bins of the one measured radius. B and C: the points
          of both sides of the axis folded onto one radius, x = |r| / R (P2 was digitized on one side only). No value is
          added at the wall: where the digitized points stop short of the wall the fit has no point there. In data set
          A a point is a 0.1 mm bin of the curve traced from the published figure, not one velocity reading, so
          neighbouring points are not independent and their number is that of the trace, not of the measurement. The
          equally spaced layouts do contain a wall point, which the interpolator extrapolates for data sets B and C
          (a line through the outermost four points, clipped at zero) and holds at the outermost bin for the three
          profiles of data set A that stop short of the wall. n_beyond_outermost counts the layout points that lie
          beyond the outermost digitized radius.

Methods (column "method"; names as in results/measured/per_profile.csv)
  LS, <model> model            least squares, 3 starts, box of the other analyses
  MAP, <model> model           the same with the Gaussian prior of the training set and an assumed noise of 1 % of the
                               largest velocity (every point counts as one independent reading)
  Slip network, No-slip network   networks trained for the layout (configs/conf_dense_*.yaml, 1 % noise, physics
                               weight 1, seeds 0, 1, 2), the three copies averaged in theta; see networks.csv
  Exact posterior mean, <model> model   src.posterior under the training prior and noise model of that model
  ..., wall velocity subtracted   data set A, no-slip estimators: the value at the wall (interpolator at x = 1) is
                               subtracted from every point first

per_profile.csv, one row per profile, input and method
  set, fluid, profile_id, tau_w, tau_y_ref, n_ref   the profile and its rheometer reference
  input, n_points, x_min, x_max   the input and its points (x = r / R)
  n_beyond_outermost           layout points beyond the outermost digitized radius (0 for native)
  method, model                the estimator and its flow model
  tau_y_hat, K_hat, n_hat, phi_hat   the estimate (phi = slip velocity / no-slip centreline velocity)
  tau_y_ratio                  tau_y_hat / tau_y_ref
  err                          flow-curve error against the rheometer law (RMS log stress difference over the two
                               decades of shear rate below the wall shear rate)
  bias                         mean signed log stress difference over the same range
  misfit                       RMS difference between the profile implied by the estimate and the input points,
                               relative to the largest input velocity
  on_bound                     fits: the estimate lies on the box
  err_copies_mean, n_copies_min, n_copies_max   networks: mean error and range of n of the three copies
  sd_beta, sd_n, sd_kappa, sd_phi, ess   posterior: standard deviations and effective sample size
  dist_network, dist_copies    posterior rows: RMS log difference between the flow curve of the network of the same
                               model and input and the posterior-mean flow curve (src.bayes_measured.curve_distance);
                               dist_copies is the mean over the three copies
  misfit_network               posterior rows: misfit of that network's implied profile
  network_in_prior_support     posterior rows: the network's estimate has non-zero prior density
  outside_prior_velocity_range the centreline velocity / R of the profile lies outside the range of the training
                               prior (P1 and two of the three P2 profiles). Their posteriors sit on the edge of the
                               prior (misfit 0.4 and more) and are not a reference; in by_fluid.csv the column is the
                               share of such profiles.

by_fluid.csv, one row per method, fluid and input: medians over the profiles of the fluid of err, err_copies_mean,
  tau_y_ratio, n_hat, phi_hat, misfit, bias, dist_network; on_bound is the share of profiles on the box, min_ess the
  smallest effective sample size, n_points_min and n_points_max the range of the number of points, and source says
  where the row comes from.

networks.csv, one row per trained network: training record, checkpoint file, and the median flow-curve error on the
  simulated test profiles of its layout (this copy; the three copies averaged; the value stored by src.run_grid in
  results/conf_dense_*/grid_summary.csv, which the average must reproduce).

synthetic_agreement.csv, one row per model and layout: the distance between the network's flow curve and the exact
  posterior-mean flow curve on the first 100 simulated test profiles of that layout (median and 90th percentile), the
  stored m = 8 values for the same test conditions (results/bayes_reference/agreement_per_case.csv), and the median
  flow-curve errors of the network and of the posterior mean against the true law. This is the baseline for
  dist_network on measured profiles. synthetic_agreement_per_case.csv holds the individual profiles.

Number of native points per profile (x_outer = outermost radius with data on every side the interpolator uses;
m24_beyond and m48_beyond = layout points beyond it)
profile_id set  native_points  x_innermost  x_outermost  x_outer  m24_beyond m48_beyond
  F1_dP900   A             76       0.0000       1.0000   1.0000           0          0
 F1_dP1070   A             76       0.0000       1.0000   1.0000           0          0
 F1_dP1280   A             76       0.0000       1.0000   1.0000           0          0
 F1_dP1490   A             76       0.0000       1.0000   1.0000           0          0
 F1_dP1950   A             76       0.0000       1.0000   1.0000           0          0
 F1_dP1990   A             76       0.0000       1.0000   1.0000           0          0
  F2_dP830   A             74       0.0000       1.0000   1.0000           0          0
 F2_dP1450   A             76       0.0000       1.0000   1.0000           0          0
 F2_dP1590   A             76       0.0000       1.0000   1.0000           0          0
 F2_dP1650   A             76       0.0000       1.0000   1.0000           0          0
 F2_dP2680   A             76       0.0000       1.0000   1.0000           0          0
 F2_dP2720   A             76       0.0000       1.0000   1.0000           0          0
 F3_dP4934   A             72       0.0000       1.0000   1.0000           0          0
 F3_dP5561   A             52       0.0000       0.9733   0.9733           1          2
 F3_dP6878   A             60       0.0000       0.9733   0.9733           1          2
 F3_dP7147   A             48       0.0000       0.9467   0.9467           2          3
 F3_dP7360   A             58       0.0000       1.0000   1.0000           0          0
 P1_fig2_2   B             69       0.0008       0.9826   0.9826           1           
P2_fig2_3a   B             27       0.0135       0.9671   0.9671           1           
P2_fig2_3b   B             24       0.0493       0.9596   0.9596           1           
P2_fig2_3c   B             25       0.0254       0.9537   0.9537           2           
  C1_dP244   C             29       0.0061       0.9502   0.9379           2           
  C1_dP500   C             29       0.0061       0.9502   0.9379           2           
  C1_dP642   C             30       0.0270       0.9843   0.9720           1           
  C1_dP764   C             30       0.0270       0.9843   0.9720           1           
 C1_dP1020   C             30       0.0270       0.9843   0.9720           1           
 C2_dP1069   C             30       0.0270       0.9840   0.9719           1           
 C2_dP1760   C             30       0.0270       0.9840   0.9719           1           
 C2_dP2247   C             30       0.0274       0.9841   0.9715           1           
 C2_dP2464   C             30       0.0274       0.9841   0.9715           1           
 C2_dP3081   C             30       0.0274       0.9841   0.9715           1           
 C3_dP2592   C             30       0.0287       0.9885   0.9779           1           
 C3_dP3992   C             30       0.0287       0.9885   0.9779           1           
 C3_dP4751   C             30       0.0287       0.9885   0.9779           1           
 C3_dP5044   C             30       0.0287       0.9885   0.9779           1           
