"""Errors in the individual parameters (tau_y, K, n) of the estimators of the cost table (post hoc). Uses the stored
per-case estimates, no new fits:
  LS, 3 starts               results/<generator>/per_case_predictions_test.csv (m = 8, 1 % noise)
  MAP, Gaussian prior        results/hybrid/hybrid_synthetic.csv
  Network                    results/hybrid/hybrid_synthetic.csv (average of the three trained copies)
  Posterior mean, exact      results/bayes_reference/posterior_theta.csv

python -m src.param_errors   ->  results/param_errors/summary.csv and paper/tables/table_params.tex
"""
import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT
from src.metrics import flow_curve_log_rms

OUT = ROOT / "results" / "param_errors"
GENS = {"conf_noslip": "no slip", "conf_slip": "slip"}
ORDER = ["LS, 3 starts", "MAP, Gaussian prior", "Posterior mean, exact prior", "Network"]


def estimates():
    hyb = pd.read_csv(ROOT / "results" / "hybrid" / "hybrid_synthetic.csv")
    post = pd.read_csv(ROOT / "results" / "bayes_reference" / "posterior_theta.csv")
    out = []
    for gen in GENS:
        h = hyb[hyb.generator == gen]
        truth = h[h.method == "network (λ*)"].set_index("condition_id")[["tau_y", "K", "n", "tau_w"]]
        for meth, lab in (("network (λ*)", "Network"), ("MAP-NLS, 3 starts", "MAP, Gaussian prior")):
            q = h[h.method == meth].set_index("condition_id")
            out.append(pd.DataFrame(dict(generator=gen, method=lab, tau_y_hat=q.tau_y_hat, K_hat=q.K_hat,
                                         n_hat=q.n_hat)).join(truth))
        pc = pd.read_csv(ROOT / "results" / gen / "per_case_predictions_test.csv")
        pc = pc[(pc.method == "NLS (3-start)") & (pc.m == 8) & np.isclose(pc.noise, 0.01)].set_index("condition_id")
        out.append(pd.DataFrame(dict(generator=gen, method="LS, 3 starts", tau_y_hat=pc.tau_y_hat, K_hat=pc.K_hat,
                                     n_hat=pc.n_hat)).join(truth))
        p = post[post.generator == gen].set_index("condition_id").loc[truth.index]
        ty, K, n = ph.physical_from_theta(p.pm_beta.values, p.pm_n.values, p.pm_kappa.values, truth.tau_w.values)
        out.append(pd.DataFrame(dict(generator=gen, method="Posterior mean, exact prior", tau_y_hat=ty, K_hat=K, n_hat=n),
                                index=truth.index).join(truth))
    d = pd.concat(out).reset_index()
    d["beta"] = d.tau_y / d.tau_w
    d["err_tau_y_rel"] = np.abs(d.tau_y_hat - d.tau_y) / d.tau_y
    d["err_K_rel"] = np.abs(d.K_hat - d.K) / d.K
    d["err_n_abs"] = np.abs(d.n_hat - d.n)
    d["err_fc"] = flow_curve_log_rms(d.tau_y_hat.values, d.K_hat.values, d.n_hat.values, d.tau_y.values, d.K.values,
                                     d.n.values, d.tau_w.values)
    return d


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    d = estimates()
    assert d.groupby(["generator", "method"]).size().eq(500).all()
    rows = []
    for (gen, meth), q in d.groupby(["generator", "method"]):
        small = q.beta < 0.15
        rows.append(dict(generator=gen, method=meth, tau_y=q.err_tau_y_rel.median(),
                         tau_y_small_plug=q.err_tau_y_rel[small].median(),
                         tau_y_large_plug=q.err_tau_y_rel[~small].median(), K=q.err_K_rel.median(),
                         n=q.err_n_abs.median(), flow_curve=q.err_fc.median(), n_small_plug=int(small.sum())))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(s.round(4).to_string(index=False))
    lines = []
    for meth in ORDER:
        a, b = (s[(s.generator == g) & (s.method == meth)].iloc[0] for g in GENS)
        cells = [f"{100 * a[c]:.0f} / {100 * b[c]:.0f}" for c in ("tau_y_small_plug", "tau_y_large_plug", "K")]
        cells += [f"{a.n:.3f} / {b.n:.3f}", f"{100 * a.flow_curve:.1f} / {100 * b.flow_curve:.1f}"]
        lines.append(f"{meth} & " + " & ".join(cells) + r" \\")
    (ROOT / "paper" / "tables" / "table_params.tex").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
