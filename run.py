"""One entry point for every result, figure and table. Run from the repository root:

    python run.py test            # unit and physics tests (~5 s)
    python run.py mve             # small synthetic pilot: data -> fits -> networks -> evaluation (~1 min)
    python run.py benchmark       # synthetic benchmarks, no-slip and slip generators (~5 min)
    python run.py experiment      # the three experimental data sets: tables and zero-shot evaluation (~5 min)
    python run.py hybrid          # speed, error tails, fits started at the network's output (needs 'benchmark')
    python run.py robustness      # bounds, sensitivity, detectors, exact Bayesian references (~40 min)
    python run.py generalization  # simulation budget with and without physics loss, training range (~105 min)
    python run.py extended        # error bars, several pressure gradients, square duct, sensor placement, checks (~2.7 h)
    python run.py grid            # measurement points x noise for both generators, 4 to 96 points (~2 h)
    python run.py checks          # measured-profile table, dense profiles, network size, noise mismatch (~2 h)
    python run.py libraries       # large networks, posterior-estimating flows and an independent sampler, with
                                  # PyTorch, sbi and emcee (requirements-ml.txt; a GPU helps)
    python run.py paper           # all figures, tables and numbers of the paper (paper/figures, paper/tables, paper/journal)
    python run.py all             # everything above, in order (roughly half a day on 2 CPU cores)

Each step prints what it runs. Results land in results/, paper figures in paper/figures/.
"""
import subprocess
import sys

STEPS = {
    "test": [["-m", "tests.run_tests"]],
    "mve": [
        ["-m", "src.sample_synthetic", "--config", "configs/mve.yaml"],
        ["-m", "src.fit_nls", "--config", "configs/mve.yaml"],
        ["-m", "src.train_synthetic", "--config", "configs/mve.yaml", "--all"],
        ["-m", "src.evaluate", "--config", "configs/mve.yaml"],
        ["-m", "src.probe_slip", "--config", "configs/mve.yaml"],
    ],
    "benchmark": [
        [*args, "--config", f"configs/{cfg}.yaml"]
        for cfg in ("conf_noslip", "conf_slip")
        for args in (["-m", "src.sample_synthetic"], ["-m", "src.fit_nls"],
                     ["-m", "src.train_synthetic", "--all"], ["-m", "src.evaluate"], ["-m", "src.eval_map"])
    ],
    "experiment": [
        ["-m", "src.experimental_ingest"],
        ["-m", "src.eval_experimental"],
        ["-m", "src.ingest_peixinho"],
        ["-m", "src.eval_peixinho"],
        ["-m", "src.slip_removal"],
        ["-m", "src.ingest_garciablanco"],  # data set C
        ["-m", "src.eval_lab3"],
    ],
    "hybrid": [["-m", "src.hybrid"]],
    "robustness": [
        ["-m", "src.identifiability"],
        *[["-m", "src.sample_synthetic", "--config", f"configs/conf_slip_phi{v}.yaml"] for v in (1, 4)],
        ["-m", "src.sensitivity"],
        ["-m", "src.sensitivity", "yield"],  # digitization uncertainty and the yield stress of single profiles (~10 min)
        ["-m", "src.consistency_check"],  # label-free reliability check (needs 'benchmark' checkpoints)
        ["-m", "src.detector_check"],     # misfit check vs wall-velocity and input-distance detectors, other mismatches
        ["-m", "src.detector_check", "fit"],  # checks that add a least-squares fit to the network
        ["-m", "src.bayes_reference"],    # exact posterior of every test profile (closed-form prior, ~35 min)
        ["-m", "src.bayes_agreement"],    # network vs posterior mean per profile; parameter error against the minimum
        ["-m", "src.bayes_measured"],     # exact posterior of every measured profile under both training models
    ],
    "generalization": [                   # post hoc; needs 'robustness' (posterior means) and data set C
        ["-m", "src.generalization", "budget"],     # networks trained on 250-50,000 simulations (~40 min)
        ["-m", "src.generalization", "budget_agreement"],
        ["-m", "src.generalization", "budget_ci"],
        ["-m", "src.generalization", "budget_lam0"],  # the same without the physics loss (~25 min)
        ["-m", "src.generalization", "budget_lam0_agreement"],
        ["-m", "src.generalization", "physics_ci"],
        ["-m", "src.generalization", "wide"],       # wide-prior networks; LS/MAP on a wide test set (~35 min)
        ["-m", "src.eval_wide_real"],
    ],
    "extended": [                         # post hoc extension; needs 'robustness'
        ["-m", "src.uq", "train"], ["-m", "src.uq", "evaluate"],               # calibrated uncertainty (~5 min)
        ["-m", "src.multi_profile", "bound"], ["-m", "src.multi_profile", "synthetic"],
        ["-m", "src.multi_profile", "experimental"],                          # several pressure gradients (~10 min)
        ["-m", "src.multi_profile", "tube"],                                  # flow rate only, no velocity profile
        ["-m", "src.duct_study", "emulator"], ["-m", "src.duct_study", "data"],  # square duct: ~35 min on 2 cores
        ["-m", "src.duct_study", "fit"], ["-m", "src.duct_study", "summary"],   # networks and fits (~90 min)
        ["-m", "src.layout_study", "run"], ["-m", "src.layout_study", "summary"],  # sensor placement (~6 min)
        ["-m", "src.param_errors"],                                           # individual parameters (Appendix B)
        ["-m", "src.expert_checks", "all"],  # gradient method, 20 points, no wall reading, slip law, design (~6 min)
    ],
}
STEPS["grid"] = [
    *[["-m", mod, "--config", f"configs/conf_{kind}_{g}.yaml"] for kind in ("grid", "dense") for g in ("noslip", "slip")
      for mod in ("src.sample_synthetic", "src.run_grid")],   # 4 to 12 points, then 24 to 96 points
    ["-m", "src.clip_check"],  # needs the grid's synthetic data
]
STEPS["checks"] = [                       # needs every step above
    ["-m", "src.measured_summary"],       # every estimator on the measured profiles, one protocol, several scores
    ["-m", "src.dense_budget"],           # 96 points: networks trained on 2500 to 25,000 simulations
    ["-m", "src.capacity"],               # networks of other sizes
    ["-m", "src.noise_robustness"],       # measurement errors the estimators do not expect
    ["-m", "src.duct_study", "onestart"], # duct fits from a single start (solver calls)
    ["-m", "src.pinn_baseline", "sweep"], ["-m", "src.pinn_baseline", "run"],   # a PINN on the test profiles (~20 min)
    ["-m", "src.pinn_baseline", "refine"],
    ["-m", "src.posterior_convergence"],  # numerical accuracy of the exact posterior
    ["-m", "src.measured_dense"],         # measured profiles at 24 and 48 points and on all digitized points
    ["-m", "src.duct_slip_study", "data"], ["-m", "src.duct_slip_study", "train"],   # duct with wall slip (~15 min)
    ["-m", "src.duct_slip_study", "fit"], ["-m", "src.duct_slip_study", "summary"],
]
STEPS["libraries"] = [                    # needs requirements-ml.txt; not part of "all" (a GPU helps)
    ["-m", "src.scaleup", "regress"],
    ["-m", "src.scaleup", "seeds"], ["-m", "src.scaleup", "npe"], ["-m", "src.scaleup", "summary"],
    ["-m", "src.posterior_check"],        # the exact posterior again, by emcee and by quadrature
    ["-m", "src.wrong_law"],              # Casson fluids estimated with the Herschel-Bulkley law (no extra package)
]
STEPS["paper"] = [["-m", "src.paper_figures"],             # paper/figures and paper/tables from the results above
                  ["-m", "src.param_errors"],
                  ["-m", "src.paper_numbers"]]  # every number quoted in the paper
STEPS["all"] = (STEPS["test"] + STEPS["mve"] + STEPS["benchmark"] + STEPS["experiment"] + STEPS["hybrid"]
                + STEPS["robustness"] + STEPS["generalization"] + STEPS["extended"] + STEPS["grid"] + STEPS["checks"]
                + STEPS["paper"])


def main():
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        print(__doc__)
        sys.exit(1)
    for args in STEPS[sys.argv[1]]:
        print(f"\n>>> python {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, *args], check=True)
    print(f"\nDone: '{sys.argv[1]}'.")


if __name__ == "__main__":
    main()
