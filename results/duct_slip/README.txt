Square duct with power-law wall slip: five unknowns, four of them shape parameters.
Results of python -m src.duct_slip_study (solver src/duct_slip.py, tests tests/test_duct_slip.py). Run of 22 Nov 2026.

Question
  In the no-slip duct a table of the solver over (B, n) made the fit fast, so a network was not needed. Here the flow
  depends on four shape parameters (B, n, phi, q) and a scale kappa. Three routes are compared on the same test
  profiles, and a fourth gets a cost estimate:
    route 1  amortized inverse network (measurements -> theta)
    route 2  MAP fit with a neural emulator of the forward model, trained on the same simulations
    route 3  MAP fit that calls the solver
    route 4  tensor-grid table of the solver (not run)

Model
  theta = (B, n, kappa, phi, q); u = a exp(-kappa / n) u*(x, y; B, n, phi, q), a = 7.5 mm, B = tau_y / tau_w,
  kappa = ln(K / tau_w), tau_w = mean wall shear stress. Local slip law u_s = c tau_wall^q, dimensionless
  u*_s = S (tau*_wall)^q, and phi = S / u*_c0(B, n) with u*_c0 the no-slip centreline velocity from the table of the
  no-slip study (results/duct/emulator_N28.npz, class Emulator of src/duct_study.py). phi is the slip velocity at the
  mean wall stress over the no-slip centreline velocity.
  Prior: tau_y, K, n as configs/conf_noslip.yaml, B ~ U(0.05, 0.85), phi ~ U(0, 2), q ~ U(1, 3.5). Filters on the
  solved flow: Re = 8 rho U^2 / tau_w <= 2100 and centreline velocity between 1 mm/s and 1 m/s.
  Measurements: 16 velocities, columns 1-8 on the mid-plane from the axis to the middle of the wall, columns 9-16 on
  the diagonal from the axis to the corner, equally spaced, end points included (the axis is read twice). Gaussian
  noise, standard deviation 1 % of the clean centreline velocity. Training and validation flows on the N = 28 mesh,
  test flows on the N = 42 mesh.

Settings chosen for this study
  Box for the network output and the fits: B [0, 0.95], n [0.2, 1.2], kappa [-7, 3] (the box of the no-slip duct
    study), phi [0, 3] (the box of the pipe slip study), q [0.5, 4].
  Pre-screen of prior draws: a draw is solved only if it can pass the filters for some slip (the no-slip flow from the
    table must not already break the Reynolds or the upper velocity limit, and the centreline velocity must reach the
    lower limit when the slip adds up to 4 S). The filters are then applied to the solved flow. The largest gain
    measured was 1.53 S (generation_log.json), so the pre-screen removed no draw that the filters would have kept.
  Emulator: an MLP from (B, n, phi, q) to u*_k / (u*_c0(B, n) (1 + phi)), k = 1..16, two hidden layers of 64 SiLU
    units (the size of the inverse network), linear output, mean squared error, Adam (batch 128, learning rate 2e-3
    halved after 40 epochs without improvement of the validation error, stop below 2e-5). Dividing by u*_c0 (1 + phi)
    uses the no-slip table, which already defines phi; it removes the orders of magnitude that u* spans. Four sizes
    were compared on the validation set (emulator_sizes.csv). All are far below the 1 % noise; the smallest was kept.
  Both fits use the settings of fit in src/duct_study.py (trust-region reflective least squares, finite-difference
    Jacobian with relative step 1e-4, at most 200 residual evaluations per start). The emulator fit could use an
    analytic Jacobian; it does not, so that the two fits differ in the forward model only.
  Starts: start 0 is the centre of the box; starts 1 and 2 are uniform in the box, the same for every method.
    "1 start" is start 0 of the three-start run, with its own time and evaluation count.
  Prior of the MAP fits: Gaussian with the mean and standard deviation of the theta of the training flows (of the N
    flows the emulator saw for route 2, of all 20,000 for route 3).
  Solver fits: one cache per profile; a new point starts from the nearest solved one, at the last continuation level
    when it is closer than 0.2 % of the box in every parameter (a finite-difference step), three levels back otherwise.
    kappa only rescales and costs no solve.
  Clock: the machine was shared and loaded. Each run times cold solves on the N = 28 mesh in its own process, and
    times are also given as multiples of that solve (columns *_cold_solves). Counts do not depend on the load.

Solver validation (python -m tests.test_duct_slip prints these; convergence.csv has the mesh table)
  (a) no-slip limit, S = 1e-9 u*_c0: largest nodal difference to SquareDuct 1.8e-9, 2.2e-8 and 4.0e-8 of the
      centreline velocity for (B, n) = (0, 1), (0.3, 0.5), (0.6, 0.4).
  (b) global force balance, mean dimensionless wall stress minus 1: at most 4e-16 with the regularized wall law of the
      solver, at most 1.5e-12 with the power law itself (four parameter sets). None of the 24,816 solves of the data
      generation failed to converge.
  (c) q = 1, phi = 200: the wall average of the slip velocity equals S to 2e-16 and the velocity is uniform to within
      0.6 % (Newtonian) and 0.7 % (B = 0.3, n = 0.5) of S; the departure falls as 1 / phi.
  (d) mesh N = 28 against N = 42, largest change of the 16 velocities relative to the centreline velocity: 0.06 %
      (B 0.3, n 0.5, phi 1, q 2), 0.03 % (0.2, 0.6, 0.3, 1), 0.16 % (0.6, 0.4, 2, 3.5). It grows with B: 0.44 % at
      (0.8, 0.4, 1.5, 3) and 1.9 % at (0.85, 0.36, 0.5, 1), the corner of the prior where the yielded layer is thin.
  The bulk regularization (eps = 1e-4, taken from src/duct.py so that S -> 0 returns its solution) is not converged in
  that corner either: eps = 1e-5 changes the velocities by 0.8 % at B = 0.8 and 5.9 % at B = 0.85, n = 0.36, and by
  less than 0.1 % for B <= 0.6. The no-slip study has the same limitation (results/duct/convergence.csv).

Files

generation_log.json, one block per split (train, val, test) and "total"
  n                      flows kept
  mesh                   cells per side of the quarter domain
  prior_draws            prior draws made (blocks of 4096)
  solves                 solver calls made
  solves_needed          solver calls up to the last flow kept
  accepted_of_solved     solved flows that passed the filters
  not_converged          solves in which a Newton level did not converge
  wall_s, processes      wall time of the split and number of worker processes
  median_solve_ms, mean_solve_ms, sum_solve_s           wall time per solve, measured inside the workers
  median_solve_cpu_ms, mean_solve_cpu_ms, sum_solve_cpu_s   CPU time per solve
  median_newton_iterations   Newton iterations per solve (all continuation levels)
  max_centreline_gain_per_slip   largest (u*_c - u*_c0) / S among kept flows with phi >= 0.05
  prescreen_bound        the bound on that gain assumed by the pre-screen
  solves_for_first_n     (train) solver calls needed for the first 2,500, 10,000 and 20,000 kept flows
  The data were generated twice. The arrays of the two runs are identical bit for bit; the first run, on a busier
  machine, took 384 s with a median of 48 ms per solve.

convergence.csv, one row per parameter set (python -m src.duct_slip_study convergence)
  B, n, phi, q
  mesh14_vs_84 ... mesh56_vs_84   largest change of the 16 velocities against the N = 84 mesh, relative to the
                         centreline velocity
  mesh28_vs_42           the same between the training mesh and the test mesh
  eps1e4_vs_1e5          final bulk regularization 1e-4 against 1e-5 (N = 28)
  d1e6_vs_1e8            final wall regularization 1e-6 against 1e-8 (N = 28)
  ms_mesh28, ms_mesh42   time of one cold solve

emulator_sizes.csv, one row per training size and emulator size (python -m src.duct_slip_study emulator_sizes)
  N_train, hidden        training flows and hidden layers
  epochs_run, train_cpu_s
  median, p95, max       over the 1,000 validation conditions, of the largest error of the 16 velocities relative to
                         the centreline velocity

training_log.csv, one row per trained network
  kind                   inverse (route 1) or emulator (route 2)
  N, seed, hidden        training flows, initialization, hidden layers
  best_epoch, epochs_run
  val_loss               inverse: mean over the five parameters of the squared error in units of the training
                         standard deviation; emulator: mean squared error of the scaled targets
  val_rms_target         emulator: RMS validation error of u*_k / (u*_c0 (1 + phi))
  train_wall_s, train_cpu_s
  ref_solve_ms           cold solves timed in the same process: mean of the medians of 20 before and 20 after
                         the training
  train_solve_equivalents   train_wall_s / ref_solve_ms

emulator_check.csv, emulator against the solver on held-out conditions
  N_train                training flows of the emulator
  heldout                "validation, N = 28 mesh" (the mesh of the training flows: the error of the emulator) or
                         "test, N = 42 mesh" (the error of the emulator plus the mesh difference)
  n_conditions
  error                  per condition, |u_emulator - u_solver| / u_centre: its largest value or its RMS over the 16
                         velocities
  median, p95, max       over the conditions

per_case.csv, one row per method and test profile
  method                 "Prior mean (no data)": the mean theta of the training flows for every profile
                         "Network, N = ...": route 1, mean of the three initializations
                         "MAP, emulator, N = ..., 3 starts" / "1 start": route 2 in the box
                         "MAP, emulator, N = ..., 3 starts, training range": the same with the bounds of B, n, phi, q
                           cut to the range of the emulator's training flows (a check, not a route)
                         "MAP, solver, start at the box centre" / "start at the network estimate (N = 20000)":
                           route 3, first 40 test profiles
  route, N_train         0-3; training flows (0 where none are used)
  condition_id           test profile
  beta, n, kappa, phi, q               true theta (beta is B)
  B_hat, n_hat, kappa_hat, phi_hat, q_hat   estimate
  err                    flow-curve error, flow_err of src/duct_study.py (RMS log stress difference over the two
                         decades of shear rate below the shear rate at the mean wall stress)
  cost                   fits: half the sum of squared residuals at the estimate
  seconds                fits: time of the fit (all starts; the network-start fit includes the network)
  evals                  fits: forward-model evaluations (route 2) or solver calls (route 3)
  newton                 route 3: Newton iterations of all solver calls

summary.csv, one row per method and subset
  subset                 "all test" (300 profiles) or "solver subset" (the 40 profiles of route 3)
  n, median, rms, share_gt_10pct   of err
  median_lo, median_hi   95 % bootstrap interval of the median (10,000 resamples of the profiles)
  medae_beta, medae_n, medae_kappa, medae_phi, medae_q   median absolute error of each parameter
  corr_phi, corr_q       correlation of the estimate with the truth

paired.csv, method a against method b on the same profiles (the same resamples as summary.csv)
  a, b, subset, n, median_a, median_b
  diff_of_medians (+ _lo, _hi)       median err of a minus median err of b, 95 % bootstrap interval
  median_of_diffs (+ _lo, _hi)       median over profiles of err_a - err_b, 95 % bootstrap interval
  share_a_lower          share of profiles on which a has the lower err
  diff_share_gt_10pct (+ _lo, _hi)   difference of the shares above 10 %
  diff_rms (+ _lo, _hi)              difference of the RMS errors
  share_same_estimate    share of profiles on which the two estimates agree within 1e-3 in every parameter
  median_max_abs_dtheta  median over profiles of the largest parameter difference

timing.csv, one row per method; every time of the fit run on one clock
  n_profiles             profiles timed
  ms_per_profile         network: median of 100 single-profile calls (features and three networks); fits: median
                         time of a fit
  ms_batched             network: time per profile when all profiles are evaluated at once
  forward_evals_per_profile   median forward-model evaluations per fit (emulator evaluations or solver calls)
  solver_calls_per_profile    median solver calls per fit
  ms_per_forward_eval    one emulator evaluation (median of 1,000), or the mean time of a warm-started solver call
  newton_per_solver_call mean Newton iterations of a warm-started solver call (a cold solve takes about 32)
  ref_cold_solve_ms      median of 100 cold solves on the N = 28 mesh in the fit run
  cold_solves_per_profile   ms_per_profile / ref_cold_solve_ms
  time_ratio_to_fastest  ms_per_profile over that of the fastest method of the run
  offline_solves         solver calls for the training flows used (solves_for_first_n) plus the validation flows
  offline_train_s, offline_train_cpu_s   training time (three networks for route 1, one emulator for route 2)
  offline_train_cold_solves   training time in cold solves of the training process (training_log.csv)
  offline_total_cold_solves   offline_solves + offline_train_cold_solves
  offline_total_s        offline_total_cold_solves times ref_cold_solve_ms

breakeven.csv, pairs of methods
  more_offline, less_offline   the two methods, ordered by offline cost
  offline_a_cold_solves, offline_b_cold_solves, per_profile_a_cold_solves, per_profile_b_cold_solves
                         a is more_offline, b is less_offline
  breakeven_profiles     number of profiles beyond which more_offline is cheaper in total; inf when it is also the
                         slower one per profile (less_offline is then cheaper from the first profile)
  Network and emulator fit at the same N share the simulations and differ by the training time only, which was
  measured under load; those rows are not robust. The last rows before the solver pair compare the network at 10,000
  and 20,000 flows with the emulator fit at 2,500 flows, which is as accurate as the emulator fit at 20,000.

table_cost.csv, a tensor grid over (B, n, phi, q), not run
  nodes_per_parameter, solves        20 and 40 nodes; solves = nodes^4
  ms_per_solve_generation, cpu_ms_per_solve_generation   median time per solve of the training split
  cpu_hours_generation   solves times the median CPU time per solve
  ms_per_solve_fit_run, hours_fit_run_clock   the same on the clock of the fit run
  ratio_to_solves_for_20000_simulations   solves over the solver calls spent on 20,000 training and 1,000
                         validation flows
  solver_fits_for_same_solver_calls   solves over the solver calls of one route-3 fit from the box centre
  solver_fits_for_same_time           the same in time (a warm-started call is cheaper than a cold solve)
  Whether 20 nodes per parameter interpolate well enough was not tested.

What the numbers show (300 test profiles; route 3 on the first 40)
  Flow-curve error, median [95 % interval], share above 10 %:
    prior mean, no data              39 %
    network        N = 2,500         3.5 % [3.1, 3.9]   6.7 %
                   N = 10,000        2.6 % [2.5, 2.9]   4.7 %
                   N = 20,000        2.7 % [2.4, 2.9]   4.3 %
    MAP, emulator  N = 2,500         2.5 % [2.1, 2.7]   6.3 %
                   N = 10,000        2.4 % [2.1, 2.7]   7.0 %
                   N = 20,000        2.4 % [2.1, 2.7]   6.3 %
    MAP, solver    (40 profiles)     2.4 % [1.6, 3.2]   2.5 %   (emulator fits on the same 40: 2.4 %)
  Network minus emulator fit, difference of the medians: +1.05 points [0.69, 1.44] at 2,500 flows, +0.24 [-0.03, 0.49]
  at 10,000 and +0.26 [0.00, 0.49] at 20,000. The network has the lower RMS error at 20,000 (4.6 % against 5.3 %,
  difference -0.74 points [-1.38, -0.15]); that difference goes when the fit is kept inside the range of the training
  flows (4.8 %, difference -0.21 [-0.63, 0.19]). In squared error of theta (units of the training standard deviation,
  mean over the five parameters, from per_case.csv) the network at 20,000 is at 0.168 and the fit at 0.185.
  The emulator reproduces the solver within 0.05 % of the centreline velocity (median; 0.14 % at the 95th percentile)
  from 2,500 flows and 0.02 % (0.05 %) from 20,000, and its fit returns the estimates of the solver fit (same median
  error; largest parameter difference 0.009 at 2,500 and 0.004 at 20,000 in the median). One start gives the estimate
  of three starts on all 300 profiles.
  Slip parameters: phi is recovered to 0.02 (median absolute error; 0.52 for the prior mean), q to 0.13 (0.55 for the
  prior mean; correlation with the truth 0.92). The weakest parameter is n (0.05 against 0.08 for the prior mean).
  Time per profile: network 0.13-0.19 ms; emulator fit 27 ms with one start (128 evaluations) and 98 ms with three;
  solver fit 0.38 s (median 104.5 warm-started solver calls, the time of 17 cold solves) from the box centre and
  0.13 s (42.5 calls) from the network estimate. Offline: 3,934, 12,431 and 23,711 solver calls for 2,500, 10,000
  and 20,000 flows with the validation set, plus training worth 600-5,200 cold solves (network) or 1,000-3,200
  (emulator).
  Break-even against the solver fit: 270, 860 and 1,730 profiles for the network and 320, 920 and 1,730 for the
  emulator fit with one start (N = 2,500, 10,000, 20,000). A table costs 160,000 solves (1.3 CPU hours, 6.7 times the
  largest training set) with 20 nodes and 2,560,000 (21 CPU hours, 108 times) with 40.

Reproduce (from the repository root, environment ~/.venvs/invrheo, OMP_NUM_THREADS=1)
  python -m tests.test_duct_slip                  2 s (python -m tests.run_tests runs all 70 tests of the repository)
  python -m src.duct_slip_study convergence       10 s
  python -m src.duct_slip_study data              24,816 solves, 225 s on 4 processes
  python -m src.duct_slip_study emulator_sizes    optional, 6 min on 4 processes
  python -m src.duct_slip_study train             3 min on 4 processes; writes checkpoints/duct_slip/
  python -m src.duct_slip_study fit               216 s, one process
  python -m src.duct_slip_study summary           5 s
  The simulated data (data/synthetic/duct_slip/) are not stored in git; "data" regenerates them identically.
  Estimates and errors repeat exactly from run to run; times do not.
