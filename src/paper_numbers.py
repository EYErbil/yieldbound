"""Every number quoted in the paper, computed from the result files.

python -m src.paper_numbers     # writes paper/journal/numbers.tex, numbers_text.json and the generated tables

The text of the paper refers to its numbers by key. This script defines every key from a file under results/ (or from
paper/figures/numbers.json, which src.paper_figures writes), so the text cannot drift from the results. For about
twenty comparative statements of the text ("more accurate than", "in every case") it also carries a check, and it
stops if one of them no longer holds or a result file is missing.
"""
import json
import re

import numpy as np
import pandas as pd

from src.config import ROOT

J = ROOT / "paper" / "journal"
TAB = ROOT / "paper" / "tables"
R = ROOT / "results"
N = {}          # key -> text
MISSING = []    # (group, error)
FL = ["F1", "F2", "F3", "P1", "P2", "C1", "C2", "C3"]


# ---------------------------------------------------------------------------------------------------- formatting
def pc(x, d=None):
    """A fraction as a percentage without the sign: one decimal below 10 %, none above (or d decimals)."""
    v = 100.0 * float(x)
    if d is not None:
        return f"{v:.{d}f}"
    return f"{v:.0f}" if abs(v) >= 9.95 else f"{v:.1f}"


def num(x, d=2):
    return f"{float(x):.{d}f}"


def big(x):
    return f"{int(round(float(x))):,}".replace(",", "{,}")


def sig(x, s=2):
    """Round to s significant digits and write as an integer with thousands separators."""
    x = float(x)
    k = int(np.floor(np.log10(abs(x)))) - (s - 1)
    return big(round(x / 10 ** k) * 10 ** k)


def rng_(vals, f=pc):
    return f(min(vals)), f(max(vals))


def group(fn):
    try:
        fn()
    except Exception as e:  # a result file that is not there yet: report, keep going
        MISSING.append((fn.__name__, f"{type(e).__name__}: {e}"))


# ---------------------------------------------------------------------------------------------------- groups
def g_basic():
    from src.config import load_config
    cfg = load_config("configs/conf_noslip.yaml")
    N["sim.n.train"], N["sim.n.val"], N["sim.n.test"] = (str(cfg["counts"][k]) for k in ("train", "val", "test"))
    from src.generalization import BUDGETS, N_WIDE, N_WIDE_TEST
    N["bud.n.min"], N["bud.n.max"] = str(min(BUDGETS)), big(max(BUDGETS))
    N["wide.n.test"], N["wide.n.train.big"] = str(N_WIDE_TEST), big(max(N_WIDE))
    tt = pd.concat([pd.read_csv(R / g / "mlp_training_all.csv") for g in ("conf_noslip", "conf_slip")])
    N["t.train.min"], N["t.train.max"] = f"{tt.train_time_s.min():.0f}", f"{tt.train_time_s.max():.0f}"
    cond = pd.read_csv(ROOT / "data" / "synthetic" / "conf_noslip" / "conditions.csv")
    N["prior.sd.n"] = num(cond[cond.split == "train"].n.std(ddof=0), 3)
    fig = json.loads((ROOT / "paper" / "figures" / "numbers.json").read_text())
    ov = fig["overview"]["laws"]  # the three laws of the first figure
    for tag, name in (("lo", "lowest yield stress"), ("hi", "highest yield stress")):
        N[f"ov.ty.{tag}"] = f"{abs(ov[name]['tau_y_change_pct']):.0f}"
        N[f"ov.n.{tag}"] = num(ov[name]["n"])
        N[f"ov.fc.{tag}"] = pc(ov[name]["flow_curve_rms"])
    for k, v in zip(("fig.A.G1", "fig.A.G2", "fig.A.G3"), fig["fig1_lab1_G_kPa_per_m"]):
        N[k] = f"{v:.2f}"
    t1 = pd.DataFrame(fig["table1"])
    N["data.re.min"], N["data.re.max"] = f"{t1.Re_min.min():.3f}", f"{t1.Re_max.max():.0f}"
    c1 = t1[t1.fluid == "C1"].iloc[0]
    N["data.C1.beta.min"], N["data.C1.beta.max"] = num(c1.beta_min), num(c1.beta_max)
    post = pd.read_csv(R / "bayes_reference" / "posterior_theta.csv")
    N["ess.min"] = big(np.floor(post.ess.min() / 1000) * 1000)
    N["ess.max"] = big(np.floor(post.ess.max() / 1000) * 1000)
    N["ess.n"] = str(len(post))
    bm = pd.read_csv(R / "bayes_measured" / "per_profile.csv")
    N["ess.meas.min"] = big(np.floor(bm.ess.min() / 1000) * 1000)


def g_refcheck():
    """Does each rheometer law describe the pipe flow it is compared with? Data set C, from the digitized profiles."""
    from src import physics as ph
    from src.expert_checks import measured
    rows = []
    for p in measured():
        if p["set"] != "C":
            continue
        uc = float(p["u"](np.array([0.0]))[0])
        pred = float(ph.hb_velocity(0.0, p["ty"], p["K"], p["n"], p["R"], 2 * p["tau_w"] / p["R"]))
        rows.append(dict(fluid=p["material_id"].replace("GB_", ""), ratio=uc / pred, slip=(uc - pred) / uc,
                         u91=float(p["u"](np.array([0.91]))[0]) / uc, tau_w=p["tau_w"]))
    d = pd.DataFrame(rows)
    c1 = d[d.fluid == "C1"].sort_values("tau_w")
    N["data.C1.dev.min"], N["data.C1.dev.max"] = pc(c1.ratio.iloc[1:].min() - 1, 0), pc(c1.ratio.iloc[1:].max() - 1, 0)
    N["data.C1.dev.lowest"] = pc(c1.ratio.iloc[0] - 1, 0)
    q = d[d.fluid != "C1"]
    N["data.C23.factor.min"], N["data.C23.factor.max"] = num(q.ratio.min(), 1), num(q.ratio.max(), 1)
    N["data.C23.slip.min"], N["data.C23.slip.max"] = pc(q.slip.min(), 0), pc(q.slip.max(), 0)
    N["data.C23.u91.min"], N["data.C23.u91.max"] = pc(q.u91.min(), 0), pc(q.u91.max(), 0)
    e = pd.read_csv(R / "multi_profile" / "experimental_by_fluid.csv")
    e = e[(e.model == "slip") & (e.inputs == "raw") & e.fluid.isin(["F1", "F2", "F3", "C1"])]
    N["pool.joint.misfit.min"], N["pool.joint.misfit.max"] = pc(e.joint_rmse_rel.min(), 0), pc(e.joint_rmse_rel.max(), 0)
    t1 = pd.read_csv(TAB / "table1.csv")
    A = t1[t1.lab.astype(str) == "1"]
    N["data.A.wall.min"], N["data.A.wall.max"] = pc(A.wall_over_centre_min.min(), 0), pc(A.wall_over_centre_max.max(), 0)
    BC = t1[t1.lab.astype(str) != "1"]
    N["data.BC.wall.max"] = pc(BC.wall_over_centre_max.max(), 0)


def g_crlb():
    from src.identifiability import crlb

    def c(b, m, n=0.55):
        return crlb(b, n, m, noise=0.01, layout="uniform", noise_ref="uc")
    N["crlb.m8.b005.ty"] = pc(c(0.05, 8)["tau_y_rel_sd"], 0)
    N["crlb.m8.b01.ty"] = pc(c(0.1, 8)["tau_y_rel_sd"], 0)
    N["crlb.m96.b01.ty"] = pc(c(0.1, 96)["tau_y_rel_sd"], 0)
    N["crlb.m8.b005.fc"] = pc(c(0.05, 8)["flowcurve_sd"])
    N["crlb.m8.b03.fc"] = pc(c(0.3, 8)["flowcurve_sd"])
    N["crlb.m8.b05.fc"] = pc(c(0.5, 8)["flowcurve_sd"])
    sdn = [c(b, 8)["sd_n"] for b in np.linspace(0.05, 0.70, 27)]
    N["crlb.m8.n.min"] = num(np.floor(1000 * min(sdn)) / 1000, 3)
    cond = pd.read_csv(ROOT / "data" / "synthetic" / "conf_noslip" / "conditions.csv")
    assert min(sdn) > cond[cond.split == "train"].n.std(ddof=0), "the bound on n is not above the prior spread"
    fig = json.loads((ROOT / "paper" / "figures" / "numbers.json").read_text())
    N["crlb.share.deficient"] = pc(fig["test_share_rank_deficient"], 0)
    for k, key in (("bound", "fig2b_rms_bound"), ("ls", "fig2b_rms_nls"), ("map", "fig2b_rms_map"),
                   ("net", "fig2b_rms_netphys"), ("pm", "fig2b_rms_postmean")):
        N[f"f2b.{k}.b1"] = pc(fig[key][0])


def g_table2():
    t = pd.read_csv(TAB / "table2.csv")
    a = {g: t[t.generator == g].set_index("method") for g in ("conf_noslip", "conf_slip")}
    ns, s = a["conf_noslip"], a["conf_slip"]
    N["t2.prior.med.ns"] = pc(ns.loc["Prior mean, no velocity data", "median"], 0)
    N["t2.net.med.ns"], N["t2.net.med.s"] = pc(ns.loc["Network", "median"]), pc(s.loc["Network", "median"])
    mse = pd.read_csv(R / "bayes_reference" / "param_mse.csv")
    for g, sfx in (("conf_noslip", "ns"), ("conf_slip", "s")):
        q = mse[mse.generator == g].set_index("estimator")
        N[f"mse.net.excess.{sfx}"] = pc(q.loc["Network", "ratio_to_posterior_mean"] - 1, 0)
        N[f"mse.net.lo.{sfx}"] = pc(q.loc["Network", "ratio_lo"] - 1, 0).replace("-", "$-$")
        N[f"mse.net.hi.{sfx}"] = pc(q.loc["Network", "ratio_hi"] - 1, 0)
        N[f"mse.map.excess.{sfx}"] = pc(q.loc["MAP, Gaussian prior", "ratio_to_posterior_mean"] - 1, 0)
    N["mse.net.excess.max"] = str(max(int(N["mse.net.excess.ns"]), int(N["mse.net.excess.s"])))
    N["mse.net.excess.min"] = str(min(int(N["mse.net.excess.ns"]), int(N["mse.net.excess.s"])))
    t2 = pd.read_csv(TAB / "table2.csv").set_index(["generator", "method"]).param_mse
    r_ns = t2[("conf_noslip", "LS")] / t2[("conf_noslip", "Prior mean, no velocity data")]
    r_s = t2[("conf_slip", "LS")] / t2[("conf_slip", "Prior mean, no velocity data")]
    assert 0.8 < r_ns < 1.2 and 2.5 < r_s < 3.5, "LS parameter error against the prior mean changed"
    for d, sfx in ((ns, "ns"), (s, "s")):
        N[f"rms.net.minus.pmfc.{sfx}"] = pc(d.loc["Network", "rms"] - d.loc["Posterior-mean flow curve$^a$", "rms"], 1)
        pri = d.loc[["MAP, Gaussian prior", "MAP, exact prior", "Posterior mean, exact prior", "Network"], "median"]
        N[f"med.prior.min.{sfx}"], N[f"med.prior.max.{sfx}"] = pc(pri.min()), pc(pri.max())
    N["tail.map.ns"] = pc(ns.loc["MAP, Gaussian prior", "share_gt_10pct"])
    N["tail.net.ns"] = pc(ns.loc["Network", "share_gt_10pct"])
    assert abs(ns.loc["Network", "share_gt_10pct"] - ns.loc["Posterior mean, exact prior", "share_gt_10pct"]) < 1e-9
    fig = json.loads((ROOT / "paper" / "figures" / "numbers.json").read_text())
    for g, sfx in (("conf_noslip", "ns"), ("conf_slip", "s")):
        v = fig[f"single_copy_medians_{g}"]["physics"]
        N[f"copies.min.{sfx}"], N[f"copies.max.{sfx}"] = pc(min(v)), pc(max(v))
    net = [ns.loc["Network", "time_ms"], s.loc["Network", "time_ms"]]
    mp = [ns.loc["MAP, Gaussian prior", "time_ms"], s.loc["MAP, Gaussian prior", "time_ms"]]
    N["t.net.ms"] = num(np.mean(net), 2)
    ratio = [m_ / n_ for m_, n_ in zip(mp, net)]
    N["t.ratio.min"], N["t.ratio.max"] = sig(min(ratio), 1), sig(max(ratio), 1)
    off = [ns.loc["(one-off) data generation + 3 network trainings, s", "time_ms"] / 1e3,
           s.loc["(one-off) data generation + 3 network trainings, s", "time_ms"] / 1e3]
    N["t.offline.ns"], N["t.offline.s"] = f"{off[0]:.0f}", f"{off[1]:.0f}"
    be = [o / ((m_ - n_) / 1e3) for o, m_, n_ in zip(off, mp, net)]
    N["t.breakeven.min"], N["t.breakeven.max"] = sig(min(be), 1), sig(max(be), 1)
    N["t.net.batch.us"] = f"{1e3 * np.mean([ns.loc['timing: network, batched, per profile', 'time_ms'], s.loc['timing: network, batched, per profile', 'time_ms']]):.0f}"
    N["grad.syn.ns"] = pc(ns.loc["Gradient method (appendix)", "median"], 0)
    N["grad.syn.s"] = pc(s.loc["Gradient method (appendix)", "median"], 0)
    ag = pd.read_csv(R / "bayes_reference" / "agreement_summary.csv").set_index(["generator", "estimator"])
    N["dist.net.ns"] = pc(ag.loc[("conf_noslip", "Network"), "median_dist_flowcurve_to_postmean"])
    N["dist.net.s"] = pc(ag.loc[("conf_slip", "Network"), "median_dist_flowcurve_to_postmean"])
    for g, sfx in (("conf_noslip", "ns"), ("conf_slip", "s")):
        nl = pd.read_csv(R / g / "nls_predictions_test.csv")
        N[f"app.ls.bound.{sfx}"] = pc(nl[nl.m == 8].nls_bound_hit.mean(), 0)


def g_budget():
    b = pd.read_csv(R / "generalization" / "budget_summary.csv")
    top = b[b.N == b.N.max()].set_index("generator")
    assert "param_mse_ratio" in b, "run python -m src.generalization budget_agreement"
    N["dist.bud.max.ns"] = pc(top.loc["conf_noslip", "median_dist_to_postmean"])
    N["dist.bud.max.s"] = pc(top.loc["conf_slip", "median_dist_to_postmean"])
    N["mse.bud.max.ns"] = pc(top.loc["conf_noslip", "param_mse_ratio"] - 1, 0)
    N["mse.bud.max.s"] = pc(top.loc["conf_slip", "param_mse_ratio"] - 1, 0)
    N["bud.t.min"], N["bud.t.max"] = f"{top.train_time_s.min() / 60:.0f}", f"{top.train_time_s.max() / 60:.0f}"
    ph = pd.read_csv(R / "generalization" / "physics_vs_data_only_ci.csv")
    q = ph[(ph.statistic == "median") & (ph.N >= 10000)]
    N["phys.gain.large"] = num(100 * (-q.physics_minus_data_only).max(), 1)
    N["_check.budget.table"] = "; ".join(
        f"{r['generator'][5:]} N={r['N']}: med {100 * r['median']:.2f} dist {100 * r['median_dist_to_postmean']:.2f} "
        f"mse ratio {r['param_mse_ratio']:.3f} [{r['param_mse_ratio_lo']:.3f}, {r['param_mse_ratio_hi']:.3f}]"
        for r in b.to_dict("records"))
    N["mse.bud.max.hi"] = pc(top.param_mse_ratio_hi.max() - 1, 0)
    N["mse.bud.max.both"] = pc(top.param_mse_ratio.max() - 1, 0)
    ten = b[b.N == 10000].set_index("generator")
    N["mse.bud.10k.ns"] = pc(ten.loc["conf_noslip", "param_mse_ratio"] - 1, 0)
    N["mse.bud.10k.s"] = pc(ten.loc["conf_slip", "param_mse_ratio"] - 1, 0)
    b0 = pd.read_csv(R / "generalization" / "budget_lam0_summary.csv")
    assert "param_mse_ratio" in b0, "run python -m src.generalization budget_lam0_agreement"
    both = b.merge(b0, on=["generator", "N"], suffixes=("", "_0"))
    # the physics term leaves the parameter error unchanged and moves the flow curve towards the posterior mean's
    assert ((both.param_mse_ratio_0 > both.param_mse_ratio_lo) & (both.param_mse_ratio_0 < both.param_mse_ratio_hi)).all()
    assert (both.median_dist_to_postmean < both.median_dist_to_postmean_0).all()
    mid = both[both.N == 2500].set_index("generator")
    for g, sfx in (("conf_noslip", "ns"), ("conf_slip", "s")):
        N[f"mse.bud.2500.{sfx}"] = pc(mid.loc[g, "param_mse_ratio"] - 1, 0)
        N[f"mse.lam0.2500.{sfx}"] = pc(mid.loc[g, "param_mse_ratio_0"] - 1, 0)
        N[f"dist.bud.2500.{sfx}"] = pc(mid.loc[g, "median_dist_to_postmean"])
        N[f"dist.lam0.2500.{sfx}"] = pc(mid.loc[g, "median_dist_to_postmean_0"])
    low = b[b.N == b.N.min()].set_index("generator")
    N["mse.bud.min.ns"] = pc(low.loc["conf_noslip", "param_mse_ratio"] - 1, 0)
    N["mse.bud.min.s"] = pc(low.loc["conf_slip", "param_mse_ratio"] - 1, 0)


def g_grid():
    def med(kind, gen, m, noise, meth):
        d = pd.read_csv(R / f"conf_{kind}_{gen}" / "grid_summary.csv")
        return float(d[(d.m == m) & np.isclose(d.noise, noise) & (d.method == meth)].err_flowcurve_logrms_median.iloc[0])
    for k, meth in (("map", "MAP-NLS"), ("net", "MLP + physics loss"), ("ls", "NLS")):
        N[f"grid.{k}.m8.ns"] = pc(med("grid", "noslip", 8, 0.01, meth))
        N[f"grid.{k}.m96.ns"] = pc(med("dense", "noslip", 96, 0.01, meth))
        N[f"grid.{k}.m96.s"] = pc(med("dense", "slip", 96, 0.01, meth))
        N[f"grid.{k}.m96.ns.n5"] = pc(med("dense", "noslip", 96, 0.05, meth))
        N[f"grid.{k}.m96.s.n5"] = pc(med("dense", "slip", 96, 0.05, meth))
        N[f"grid.{k}.m24.ns"] = pc(med("dense", "noslip", 24, 0.01, meth))
    for gen in ("noslip", "slip"):
        for nl in (0.01, 0.05):
            e = {k: med("dense", gen, 96, nl, meth) for k, meth in (("map", "MAP-NLS"), ("net", "MLP + physics loss"), ("ls", "NLS"))}
            assert e["map"] < e["net"], "the MAP fit is not ahead of the network at 96 points"
            assert (e["ls"] < e["net"]) != (gen == "slip" and nl == 0.05), "LS against the network at 96 points changed"
    z = pd.concat([pd.read_csv(R / f"conf_grid_{g}" / "grid_summary.csv").assign(gen=g) for g in ("noslip", "slip")])
    z = z[(z.noise == 0.0) & (z.m >= 6)]
    fit = z[z.method.isin(["NLS", "MAP-NLS"])].err_flowcurve_logrms_median
    failed = (z.gen == "slip") & (z.m == 12)  # the training that diverged, reported in the appendix on the estimators
    net = z[(z.method == "MLP + physics loss") & ~failed].err_flowcurve_logrms_median
    assert net.max() < 0.01 and z[(z.method == "MLP + physics loss") & failed].err_flowcurve_logrms_median.min() > 0.05
    N["app.nonoise.fit.max"] = pc(fit.max(), 1)
    N["app.nonoise.net.min"], N["app.nonoise.net.max"] = pc(net.min(), 2), pc(net.max(), 2)
    d = pd.read_csv(R / "dense_budget" / "summary.csv").set_index(["generator", "N"])
    N["dense.n.max"] = big(d.index.get_level_values("N").max())
    for g, sfx in (("noslip", "ns"), ("slip", "s")):
        for n_ in (2500, 10000, 25000):
            N[f"dense.net.{n_}.{sfx}"] = pc(d.loc[(g, n_), "median"])
        assert d.loc[(g, 25000), "median"] > d.loc[(g, 25000), "ls_median"], "the dense network caught up with LS"


def g_wide():
    w = pd.read_csv(R / "generalization" / "wide_summary.csv")

    def v(gen, ts, meth, wh, col="median"):
        q = w[(w.generator == gen) & (w.test_set == ts) & (w.method == meth) & (w["where"] == wh)]
        return float(q[col].iloc[0])
    ns, WT, CT = "conf_noslip", "wide test set", "original test set"
    N["wide.n.inside"] = str(int(v(ns, WT, "LS, 3 starts", "inside", "n")))
    N["wide.n.scale"] = str(int(v(ns, WT, "LS, 3 starts", "scale outside", "n")))
    N["wide.n.shape"] = str(int(v(ns, WT, "LS, 3 starts", "shape outside", "n")))
    net, mp, ls = "Network, original prior", "MAP, original prior", "LS, 3 starts"
    netw, mpw = "Network, wide prior, N = 20000", "MAP, wide prior"
    for k, meth in (("net", net), ("map", mp), ("ls", ls)):
        N[f"wide.{k}.shape.med"] = pc(v(ns, WT, meth, "shape outside"))
        N[f"wide.{k}.shape.tail"] = pc(v(ns, WT, meth, "shape outside", "share_gt_10pct"), 0)
    N["wide.net.scale.med"], N["wide.map.scale.med"] = pc(v(ns, WT, net, "scale outside")), pc(v(ns, WT, mp, "scale outside"))
    N["wide.net.scale.tail.s"] = pc(v("conf_slip", WT, net, "scale outside", "share_gt_10pct"))
    N["wide.map.scale.tail.s"] = pc(v("conf_slip", WT, mp, "scale outside", "share_gt_10pct"))
    N["wide.netw.shape.med"] = pc(v(ns, WT, netw, "shape outside"))
    N["wide.net.orig.med"], N["wide.netw.orig.med"] = pc(v(ns, CT, net, "all")), pc(v(ns, CT, netw, "all"))
    N["wide.map.orig.med"], N["wide.mapw.orig.med"] = pc(v(ns, CT, mp, "all")), pc(v(ns, CT, mpw, "all"))
    N["wide.netw.small.all"] = pc(v(ns, WT, "Network, wide prior, N = 2500", "all"))
    N["wide.ls.all"] = pc(v(ns, WT, ls, "all"))


def duct_convergence():
    """Mid-plane velocities against mesh and regularization (cached in results/duct/convergence.csv)."""
    f = R / "duct" / "convergence.csv"
    if f.exists():
        return pd.read_csv(f)
    from src.duct import EPS_LEVELS, SquareDuct
    x = np.arange(8) / 7
    d = {n: SquareDuct(n) for n in (28, 84)}
    rows = []
    for B, n in ((0.2, 0.6), (0.5, 0.5), (0.8, 0.4), (0.85, 0.36)):
        u = {k: v.midplane(v.solve(B, n), x) for k, v in d.items()}
        uf = d[28].midplane(d[28].solve(B, n, eps_levels=EPS_LEVELS + (3e-5, 1e-5)), x)
        rows.append(dict(B=B, n=n, mesh28_vs_84=float(np.max(np.abs(u[28] - u[84])) / u[84][0]),
                         eps1e4_vs_1e5=float(np.max(np.abs(u[28] - uf)) / u[84][0])))
    out = pd.DataFrame(rows)
    out.to_csv(f, index=False)
    return out


def g_duct():
    fig = json.loads((ROOT / "paper" / "figures" / "numbers.json").read_text())
    f8 = fig["fig8"]
    s = pd.read_csv(R / "duct" / "summary.csv")
    tim = pd.read_csv(R / "duct" / "timing.csv").set_index("method")
    gen = json.loads((R / "duct" / "generation_log.json").read_text())
    al = s[s.subset == "all test"].set_index("method")
    N["duct.solve.ms"] = sig(1e3 * f8["solve_s_median"], 2)
    N["duct.table.n"] = str(int(tim.loc["MAP, emulator", "offline_solves"]))
    N["duct.net.med"], N["duct.net.tail"] = pc(al.loc["Network, N = 10000", "median"]), pc(al.loc["Network, N = 10000", "share_gt_10pct"])
    N["duct.map.med"], N["duct.map.tail"] = pc(al.loc["MAP, emulator", "median"]), pc(al.loc["MAP, emulator", "share_gt_10pct"])
    N["duct.net2500.med"] = pc(al.loc["Network, N = 2500", "median"])
    pcase = pd.read_csv(R / "duct" / "per_case.csv")
    a = pcase[pcase.method == "Network, N = 10000"].set_index("condition_id")
    b = pcase[pcase.method == "MAP, emulator"].set_index("condition_id").loc[a.index]
    rng = np.random.default_rng(20261121)
    idx = rng.integers(0, len(a), (5000, len(a)))
    boot = np.array([np.median(a.err.values[i]) - np.median(b.err.values[i]) for i in idx])
    d0 = float(a.err.median() - b.err.median())
    N["duct.diff"] = f"{100 * d0:+.2f}".replace("+", "$+$").replace("-", "$-$")
    lo, hi = np.percentile(boot, [2.5, 97.5])
    N["duct.diff.lo"], N["duct.diff.hi"] = f"${100 * lo:.2f}$".replace("-", "{-}"), f"{100 * hi:.2f}"
    N["duct.map.solves"] = f"{tim.loc['MAP, solver', 'solver_calls_per_profile']:.0f}"
    per_call = tim.loc["MAP, solver", "ms_per_profile"] / tim.loc["MAP, solver", "solver_calls_per_profile"]
    N["duct.solve.fit.ms"] = sig(per_call, 2)
    one = pd.read_csv(R / "duct" / "onestart.csv")          # python -m src.duct_study onestart
    assert (one.max_abs_diff_theta < 1e-3).all(), "one start no longer returns the three-start estimates in the duct"
    one_s = float(one.calls.median()) * per_call / 1e3     # solver calls are counted; the cost per call is the stored one
    N["duct.one.solves"] = f"{one.calls.median():.0f}"
    N["duct.one.s"] = f"{one_s:.1f}"
    N["duct.breakeven.one"] = sig(f8["network_offline_s"] / (one_s - tim.loc["Network, N = 10000", "ms_per_profile"] / 1e3), 2)
    N["duct.ls.solves"] = f"{np.floor(tim.loc['LS, solver', 'solver_calls_per_profile']):.0f}"
    N["duct.map.s"] = f"{tim.loc['MAP, solver', 'ms_per_profile'] / 1e3:.1f}"
    N["duct.ls.s"] = f"{tim.loc['LS, solver', 'ms_per_profile'] / 1e3:.1f}"
    N["duct.net.ms"] = f"{tim.loc['Network, N = 10000', 'ms_per_profile']:.2f}"
    N["duct.warm.solves"] = f"{tim.loc['MAP, solver, network start', 'solver_calls_per_profile']:.0f}"
    N["duct.warm.s"] = f"{tim.loc['MAP, solver, network start', 'ms_per_profile'] / 1e3:.1f}"
    N["duct.offline.solves"] = big(f8["n_train_solves"] + f8["n_val_solves"])
    N["duct.offline.h"] = num(f8["network_offline_h"], 2)
    N["duct.table.h"] = num(f8["emulator_offline_h"], 2)
    N["duct.breakeven.solver"] = sig(f8["break_even_vs_solver"], 2)
    N["duct.breakeven.table"] = sig(f8["break_even_vs_emulator"], 2)
    N["duct.emu.ms"] = f"{tim.loc['MAP, emulator', 'ms_per_profile']:.0f}"
    N["duct.logged.factor"] = f"{gen['train']['solves'] / gen['train']['n']:.1f}"
    sub = pcase[pcase.beta < 0.7]
    N["duct.sub.n"] = str(int((a.beta < 0.7).sum()))
    N["duct.sub.net"] = pc(sub[sub.method == "Network, N = 10000"].err.median())
    N["duct.sub.map"] = pc(sub[sub.method == "MAP, emulator"].err.median())
    c = duct_convergence().set_index("B")
    for B, k in ((0.2, "b02"), (0.5, "b05"), (0.8, "b08"), (0.85, "b085")):
        N[f"duct.conv.mesh.{k}"] = pc(c.loc[B, "mesh28_vs_84"], 2 if B < 0.6 else 1)
        N[f"duct.conv.eps.{k}"] = pc(c.loc[B, "eps1e4_vs_1e5"], 2 if B < 0.6 else 1)


def g_measured():
    by = pd.read_csv(R / "measured" / "by_fluid.csv").set_index(["method", "fluid"])
    pp = pd.read_csv(R / "measured" / "per_profile.csv")

    def e(meth, f, col="err"):
        return float(by.loc[(meth, f), col])
    A = ["F1", "F2", "F3"]
    SN, NN, MS, LSS, LSN, MN = "Slip network", "No-slip network", "MAP, slip model", "LS, slip model", \
        "LS, no-slip model", "MAP, no-slip model"
    PM, SUB = "Exact posterior mean, slip model", "No-slip network, wall velocity subtracted"
    for f in FL:
        N[f"meas.slipnet.{f}"], N[f"meas.noslipnet.{f}"] = pc(e(SN, f)), pc(e(NN, f))
        N[f"meas.mapslip.{f}"], N[f"meas.pm.{f}"] = pc(e(MS, f)), pc(e(PM, f))
    N["meas.slipnet.A.min"], N["meas.slipnet.A.max"] = rng_([e(SN, f) for f in A])
    for f in A:
        N[f"meas.slipmodel.{f}.min"], N[f"meas.slipmodel.{f}.max"] = rng_([e(m_, f) for m_ in (SN, MS, PM)])
    N["meas.noslipnet.A.min"], N["meas.noslipnet.A.max"] = rng_([e(NN, f) for f in A])
    N["meas.copies.A.min"], N["meas.copies.A.max"] = rng_([e(NN, f, "err_copies_mean") for f in A])
    for f in A:
        N[f"meas.sub.{f}"], N[f"meas.lsns.{f}"] = pc(e(SUB, f)), pc(e(LSN, f))
        N[f"meas.ty.slipnet.{f}"], N[f"meas.ty.lsns.{f}"] = num(e(SN, f, "tau_y_ratio")), num(e(LSN, f, "tau_y_ratio"))
    N["meas.ty.ls.F1"], N["meas.n.ls.F1"], N["meas.n.ref.F1"] = num(e(LSS, "F1", "tau_y_ratio")), num(e(LSS, "F1", "n_hat")), \
        f"{e(LSS, 'F1', 'n_ref'):.3f}"
    N["meas.misfit.lsns.min"], N["meas.misfit.lsns.max"] = rng_([e(LSN, f, "misfit") for f in A])
    N["meas.misfit.noslipnet.min"] = str(int(np.floor(10 * min(e(NN, f, "misfit") for f in A)) * 10))
    PNS = "Prior mean, no data (no-slip prior)"
    for f in A:
        N[f"meas.priorns.{f}"] = pc(e(PNS, f))
    assert all(0.2 < 1 - e(NN, f) / e(PNS, f) < 0.45 for f in ("F1", "F2")) and 2.5 < e(NN, "F3") / e(PNS, "F3") < 3.0
    N["meas.misfit.P2.min"], N["meas.misfit.P2.max"] = rng_([e(SN, "P2", "misfit"), e(NN, "P2", "misfit")])
    raw = pp[(pp.method == NN) & (pp.set == "A")].set_index("profile_id").err
    sub = pp[pp.method == SUB].set_index("profile_id").err.loc[raw.index]
    N["meas.sub.improved"] = str(int((sub < raw).sum()))
    bias = [e(m, f, "bias") for m in (SN, MS, LSS, PM) for f in ("F2", "F3")]
    assert max(bias) < 0, "the slip-model estimators are not all below the rheometer law on F2 and F3"
    N["meas.bias.min"], N["meas.bias.max"] = pc(-max(bias), 0), pc(-min(bias), 0)
    dn = [e(m, f, "n_hat") - e(m, f, "n_ref") for m in (SN, MS, LSS, PM) for f in ("F2", "F3")]
    N["meas.dn.min"], N["meas.dn.max"] = num(min(dn)), num(max(dn))
    N["meas.fits.B.min"], N["meas.fits.B.max"] = rng_([e(m, f) for m in (MS, LSS, LSN, MN) for f in ("P1", "P2")])
    N["meas.map.C1.min"], N["meas.map.C1.max"] = rng_([e(m, "C1") for m in (MS, MN)])
    N["meas.ls.C1.min"], N["meas.ls.C1.max"] = rng_([e(m, "C1") for m in (LSS, LSN)])
    N["meas.prior.C23.min"], N["meas.prior.C23.max"] = rng_([e(m, f) for m in (SN, NN, MS, MN, PM) for f in ("C2", "C3")])
    N["meas.ls.C23.min"], N["meas.ls.C23.max"] = rng_([e(m, f) for m in (LSS, LSN) for f in ("C2", "C3")])
    N["grad.F1"] = pc(e("Gradient method", "F1"))
    N["grad.B.min"], N["grad.B.max"] = rng_([e("Gradient method", f) for f in ("P1", "P2")])
    N["grad.rest.min"], N["grad.rest.max"] = rng_([e("Gradient method", f) for f in ("F2", "F3", "C1", "C2", "C3")])
    six = ["F1", "F2", "F3", "P1", "P2", "C1"]
    N["app.map.sigma3.maxchange"] = num(100 * max(abs(e("MAP, slip model, assumed noise 3 %", f) - e(MS, f)) for f in six), 1)
    # exact Bayesian inference under the training models
    bm = pd.read_csv(R / "bayes_measured" / "by_fluid.csv").set_index(["model", "inputs", "fluid"])

    def d(model, inputs, f, col="dist_network_to_posterior_mean"):
        return float(bm.loc[(model, inputs, f), col])
    N["meas.dist.slip.A.min"], N["meas.dist.slip.A.max"] = rng_([d("slip", "as measured", f) for f in A])
    N["meas.dist.sub.min"], N["meas.dist.sub.max"] = rng_([d("noslip", "wall velocity subtracted", f) for f in A])
    N["meas.dist.noslip.A.min"], N["meas.dist.noslip.A.max"] = rng_([d("noslip", "as measured", f) for f in A])
    for f in A:
        N[f"meas.pmns.{f}"] = pc(d("noslip", "as measured", f, "err_posterior_mean"))
    N["meas.dist.C1.min"], N["meas.dist.C1.max"] = rng_([d(m, "as measured", "C1") for m in ("slip", "noslip")])
    N["meas.dist.slipnet.min"], N["meas.dist.slipnet.max"] = rng_([d("slip", "as measured", f) for f in A + ["C1", "C2", "C3"]])
    N["meas.dist.C23.min"], N["meas.dist.C23.max"] = rng_([d(m, "as measured", f) for m in ("slip", "noslip") for f in ("C2", "C3")])
    N["_check.misfit.postmean"] = "; ".join(f"{k}: {100 * v:.1f}" for k, v in bm.misfit_posterior_mean.items())
    w = pd.read_csv(R / "generalization" / "wide_real_by_fluid.csv")
    q = w[(w.material_id == "C1") & (w.inputs == "raw") & w.network.str.startswith("noslip network, wide")]
    N["meas.wide.C1.min"], N["meas.wide.C1.max"] = rng_(q.err.values)
    a = w[(w.inputs == "raw") & (w.network == "slip network, original prior")].set_index("material_id").err
    b = w[(w.inputs == "raw") & (w.network == "slip network, wide prior, N = 20000")].set_index("material_id").err
    ch = 100 * (b - a).loc[six]
    N["app.wide.real.min"], N["app.wide.real.max"] = f"${ch.min():.0f}$".replace("-", "{-}"), f"$+{ch.max():.0f}$"
    dm = pd.read_csv(R / "expert" / "dense_measured.csv")
    dm = dm[dm.method == "MAP (slip)"]
    for f, mid in (("C1", "GB_C1"), ("F3", "F3")):
        for m_ in ("8", "20"):
            N[f"app.dense.map.{f}.m{m_}"] = pc(dm[(dm.material_id == mid) & (dm.m.astype(str) == m_)].err.median(), 0)
    ws = pd.read_csv(R / "expert" / "wallstress_summary.csv")
    N["app.tw.maxchange"] = num(100 * ws.max_change.max(), 1)
    tv = pd.read_csv(R / "multi_profile" / "tube_viscometry.csv")
    N["tube.A.min"], N["tube.A.max"] = rng_(tv[tv.set == "A"].err.values)
    N["tube.C1"] = pc(tv[tv.fluid == "C1"].err.iloc[0])
    sl = pd.read_csv(R / "expert" / "slip_law.csv").set_index("material_id")
    for f in A:
        N[f"slip.exp.{f}"], N[f"slip.lo.{f}"], N[f"slip.hi.{f}"] = (num(sl.loc[f, k], 1) for k in ("exponent", "ci_lo", "ci_hi"))
    # table of the appendix
    PMN = "Exact posterior mean, no-slip model"
    order = [(SN, ("err", "tau_y_ratio", "n_hat", "misfit")), (MS, ("err", "tau_y_ratio", "n_hat", "misfit")),
             (LSS, ("err", "tau_y_ratio", "n_hat", "misfit")), (PM, ("err", "misfit")), (NN, ("err", "misfit")),
             (SUB, ("err",)), (MN, ("err", "tau_y_ratio", "n_hat", "misfit")), (PMN, ("err", "misfit")),
             (LSN, ("err", "tau_y_ratio", "n_hat", "misfit")), ("Gradient method", ("err",)),
             ("Prior mean, no data (slip prior)", ("err",))]
    bmf = pd.read_csv(R / "bayes_measured" / "by_fluid.csv")
    bmf = bmf[bmf.inputs == "as measured"].set_index(["model", "fluid"])
    exact = {PM: "slip", PMN: "noslip"}     # exact posteriors: error and misfit from src.bayes_measured
    lab = {"err": r"$\efc$ (\%)", "tau_y_ratio": r"$\ty/\ty^{\mathrm{rheo}}$", "n_hat": "$n$", "misfit": r"$\Delta$ (\%)"}
    name = {SN: "Slip network", MS: "MAP fit, slip model", LSS: "LS, slip model", PM: "Exact posterior mean, slip model",
            NN: "No-slip network", SUB: "No-slip network, wall velocity subtracted", LSN: "LS, no-slip model",
            MN: "MAP fit, no-slip model", PMN: PMN,
            "Gradient method": "Gradient method", "Prior mean, no data (slip prior)": "Mean of the slip prior, no velocity data"}
    lines = ["Rheometer & $n$ & " + " & ".join(f"{float(by.loc[(SN, f), 'n_ref']):.2f}" for f in FL) + r" \\", r"\addlinespace"]
    for meth, cols in order:
        for i, c in enumerate(cols):
            cells = []
            for f in FL:
                if meth in exact:
                    col = {"err": "err_posterior_mean", "misfit": "misfit_posterior_mean"}[c]
                    ok = f not in ("P1", "P2") and (exact[meth], f) in bmf.index   # B: outside the prior, no reference
                    cells.append(pc(bmf.loc[(exact[meth], f), col]) if ok else "--")
                elif (meth, f) not in by.index or not np.isfinite(by.loc[(meth, f), c]):
                    cells.append("--")
                elif c in ("err", "misfit"):
                    cells.append(pc(by.loc[(meth, f), c]))
                else:
                    cells.append(f"{float(by.loc[(meth, f), c]):.2f}")
            lines.append(f"{name[meth] if i == 0 else ''} & {lab[c]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    (TAB / "table_measured.tex").write_text("\n".join(lines[:-1]) + "\n")
    N["_check.measured.pp"] = str(len(pp))


def g_layout():
    bs = pd.read_csv(R / "expert" / "blind_synthetic.csv").set_index(["generator", "method"])
    N["app.blind.net.ns"] = pc(bs.loc[("conf_noslip", "Network"), "median"])
    lay = pd.read_csv(R / "layout" / "summary.csv").set_index(["generator", "layout", "method"])
    N["app.blind.loss.s"] = num(100 * (bs.loc[("conf_slip", "Network"), "median"]
                                       - lay.loc[("conf_slip", "uniform", "Network"), "median"]), 1)
    lp = pd.read_csv(R / "layout" / "paired_ci.csv").set_index(["generator", "method"])
    for k, m_ in (("net", "Network"), ("map", "MAP, Gaussian prior"), ("ls", "LS, 3 starts")):
        N[f"app.layout.{k}"] = num(100 * lp.loc[("conf_noslip", m_), "wall_minus_uniform_median"], 1)
    bd = pd.read_csv(R / "expert" / "blind_detection.csv").set_index("test_set")
    N["blind.det.share"] = pc(bd.loc["conf_slip", "share_large_flagged"], 0)
    N["blind.det.false"] = pc(bd.loc["conf_noslip", "flag_rate"])


def g_sens():
    mc = pd.read_csv(R / "sensitivity" / "digitization_mc_summary.csv")
    a = mc[mc.material_id.isin(["F1", "F2", "F3"])].set_index(["method", "material_id"])
    over = []
    for f in ("F1", "F2", "F3"):
        for k, meth in (("slip", "network trained with slip"), ("noslip", "network trained without slip")):
            N[f"app.mc.{k}.{f}.lo"], N[f"app.mc.{k}.{f}.hi"] = pc(a.loc[(meth, f), "p05"]), pc(a.loc[(meth, f), "p95"])
        over.append(a.loc[("network trained with slip", f), "p95"] < a.loc[("network trained without slip", f), "p05"])
    assert over == [True, False, True], f"the text says the ranges separate for F1 and F3 only; found {over}"
    ph = pd.read_csv(R / "sensitivity" / "phi_prior_summary.csv")
    q = ph[ph.method.str.startswith("network")].set_index("prior").drop(columns="method")
    base = q.loc["phi ~ U(0, 2)"]
    N["app.phi.maxchange"] = num(100 * float((q - base).abs().max().max()), 1)
    l2 = pd.read_csv(R / "sensitivity" / "lab2_uncorrected_U.csv")
    u = l2[l2.variant.str.startswith("caption")].groupby("method").err.median()
    N["meas.P2.uncorr.min"], N["meas.P2.uncorr.max"] = rng_(u.values)
    bl = pd.read_csv(R / "expert" / "blind_measured.csv")
    bl = bl[bl.network == "conf_noslip"]
    q = bl.groupby("material_id")["err"].median()
    qc = bl.groupby("material_id")["err_mean_of_copies"].median()
    for f in ("F1", "F2", "F3"):
        N[f"blind.{f}"] = pc(q[f])
        assert abs(q[f] - qc[f]) < 0.01, "the copies of the no-wall network do not agree"


def g_detect():
    thr = json.loads((R / "consistency" / "thresholds.json").read_text())
    N["det.thr.ns"], N["det.thr.s"] = pc(thr["conf_noslip"]), pc(thr["conf_slip"], 0)
    s = pd.read_csv(R / "detector_check" / "synthetic_summary.csv").set_index(["scenario", "detector"])
    N["det.slip.n"] = str(int(s.loc[("wall slip", "misfit"), "n_err_gt_10pct"]))
    N["det.slip.share"] = pc(s.loc[("wall slip", "misfit"), "share_of_err_gt_10pct_flagged"], 1)
    N["det.false"] = pc(s.loc[("in distribution", "misfit"), "flag_rate"])
    for k, sc in (("casson", "Casson fluid"), ("nhigh", "n outside range")):
        n_ = int(s.loc[(sc, "misfit"), "n_err_gt_10pct"])
        N[f"det.{k}.n"] = str(n_)
        N[f"det.{k}.misfit"] = str(int(round(n_ * s.loc[(sc, "misfit"), "share_of_err_gt_10pct_flagged"])))
    oth = s.loc[[(sc, d_) for sc in ("Casson fluid", "n outside range") for d_ in ("wall", "input", "ensemble")],
                "share_of_err_gt_10pct_flagged"]
    N["det.other.max"] = pc(oth.max(), 0)
    rs = pd.read_csv(R / "detector_check" / "real_scores.csv")
    a1 = rs[rs.lab == "lab 1"]
    assert a1[["misfit_flag", "wall_flag", "input_flag", "ensemble_flag"]].values.all(), "not every A profile is flagged"
    rr = pd.read_csv(R / "consistency" / "real_residuals.csv")
    a = rr[(rr.lab == "lab 1") & (rr.network == "conf_slip")]
    N["det.slipnet.A.pass"] = str(int((~a.flagged).sum()))
    c = rr[(rr.lab == "lab 3") & (rr.network == "conf_noslip")]
    N["det.C.pass"] = str(int((~c.flagged).sum()))
    b2 = rr[rr.lab == "lab 2"]
    assert len(b2[b2.material_id == "P2"]) == 6 and not b2[b2.material_id == "P1"].flagged.any()
    N["det.P2.flagged"] = {4: "four", 5: "five", 6: "all"}[int(b2[b2.material_id == "P2"].flagged.sum())]
    N["_check.det.C"] = c.groupby("material_id").flagged.agg(["sum", "size"]).to_dict("index").__repr__()
    N["_check.det.A.noslip.flagged"] = str(int(rr[(rr.lab == "lab 1") & (rr.network == "conf_noslip")].flagged.sum()))
    fs = pd.read_csv(R / "detector_check" / "fit_based_summary.csv").set_index(["scenario", "detector"])
    sc = pd.read_csv(R / "detector_check" / "fit_based_scores.csv")
    N["det.ls.casson"] = pc(sc[sc.scenario == "Casson fluid"].ls_misfit.median(), 2)
    N["det.ls.indist"] = pc(sc[sc.scenario == "in distribution"].ls_misfit.median(), 2)
    both = "range_conflict_or_net_vs_ls"
    N["det.nhigh.either"] = pc(fs.loc[("n outside range", both), "share_of_err_gt_10pct_flagged"], 0)
    N["det.nhigh.range"] = pc(fs.loc[("n outside range", "range_conflict"), "share_of_err_gt_10pct_flagged"], 0)
    N["det.nhigh.netls"] = pc(fs.loc[("n outside range", "net_vs_ls"), "share_of_err_gt_10pct_flagged"], 0)
    N["det.casson.either"] = pc(fs.loc[("Casson fluid", both), "share_of_err_gt_10pct_flagged"], 0)
    N["det.either.false"] = pc(fs.loc[("in distribution", both), "flag_rate"])


def g_uq():
    s = pd.read_csv(R / "uq" / "synthetic_summary.csv")
    N["uq.n.train"] = big(10000)
    c90 = s[[f"cov90_{k}" for k in ("beta", "n", "kappa")]].values
    c50 = s[[f"cov50_{k}" for k in ("beta", "n", "kappa")]].values
    rk = s[[f"spearman_sig_postsd_{k}" for k in ("beta", "n", "kappa")]].values
    N["uq.cov90.min"], N["uq.cov90.max"] = pc(c90.min(), 0), pc(c90.max(), 0)
    N["uq.cov50.min"], N["uq.cov50.max"] = pc(c50.min(), 0), pc(c50.max(), 0)
    N["uq.rank.min"], N["uq.rank.max"] = num(rk.min()), num(rk.max())
    rf = pd.read_csv(R / "uq" / "real_by_fluid.csv")
    q = rf[rf.network == "slip"].set_index("material_id").cov90
    N["uq.real.low.min"], N["uq.real.low.max"] = rng_([q[f] for f in ("F2", "F3", "P1")], lambda v: pc(v, 0))
    N["_check.uq.real"] = "; ".join(f"{k}: {v:.2f}" for k, v in q.items())
    per = pd.read_csv(R / "uq" / "synthetic_per_case.csv")
    edges = [0.05, 0.25, 0.45, 0.65, 0.85]
    cov = []
    for g_, q_ in per.groupby("generator"):
        b = np.digitize(q_.beta, edges[1:-1])
        for k in ("beta", "n", "kappa"):
            for j in range(4):
                cov.append(float(np.mean(np.abs(q_[f"z_{k}"][b == j]) <= 0.6745)))
    N["uq.cond.min"], N["uq.cond.max"] = pc(min(cov), 0), pc(max(cov), 0)


def g_pool():
    b = pd.read_csv(R / "multi_profile" / "bound.csv")
    one = b[b.J == 1].rel_sd_tau_y
    N["pool.bound.single.min"], N["pool.bound.single.max"] = pc(one.min(), 0), pc(one.max(), 0)
    N["pool.bound.all"] = pc(b[b.J == 6].rel_sd_tau_y.iloc[0], 1)
    db = pd.read_csv(R / "expert" / "design_bound.csv")
    q = db[np.isclose(db.n, 0.5)]
    N["pool.bound.pair"] = pc(q[np.isclose(q.beta1, 0.1) & np.isclose(q.beta2, 0.5)].rel_sd_tau_y.iloc[0])
    N["pool.bound.b01"] = pc(q[np.isclose(q.beta1, 0.1) & np.isclose(q.beta2, 0.1)].rel_sd_tau_y.iloc[0], 0)
    s = pd.read_csv(R / "multi_profile" / "synthetic_per_fluid.csv")
    for g, sfx in (("conf_noslip", "ns"), ("conf_slip", "s")):
        q = s[s.generator == g]
        for k, col in (("single", "single_profile"), ("mean", "pooled_mean"), ("weighted", "pooled_weighted"),
                       ("once", "pooled_once"), ("jls", "joint_ls"), ("jmap", "joint_map")):
            N[f"pool.syn.{k}.{sfx}"] = pc(q[col].median(), 2 if q[col].median() < 0.00995 else 1)
    cv = pd.read_csv(R / "multi_profile" / "synthetic_pooled_coverage.csv")
    q = cv[cv.pooling == "once"]
    N["pool.cov90.min"], N["pool.cov90.max"] = pc(q.coverage90.min(), 0), pc(q.coverage90.max(), 0)
    qw = cv[cv.pooling == "weighted"]
    N["pool.cov90.weighted.min"], N["pool.cov90.weighted.max"] = pc(qw.coverage90.min(), 0), pc(qw.coverage90.max(), 0)
    e = pd.read_csv(R / "multi_profile" / "experimental_by_fluid.csv")
    e = e[(e.model == "slip") & (e.inputs == "raw")].set_index("fluid")
    for f in ("F1", "F2", "F3", "P2", "C1"):
        N[f"pool.single.{f}"], N[f"pool.once.{f}"], N[f"pool.jls.{f}"] = pc(e.loc[f, "single_profile_median"]), \
            pc(e.loc[f, "pooled_once"]), pc(e.loc[f, "joint_ls"])
        N[f"pool.ty.once.{f}"] = num(e.loc[f, "once_tau_y"] / e.loc[f, "tau_y_ref"])
        N[f"pool.ty.jls.{f}"] = num(e.loc[f, "joint_tau_y"] / e.loc[f, "tau_y_ref"])
        N[f"pool.ty.jmap.{f}"] = num(e.loc[f, "joint_map_tau_y"] / e.loc[f, "tau_y_ref"])
    r4 = [e.loc[f, "once_tau_y"] / e.loc[f, "tau_y_ref"] for f in ("F1", "F2", "F3", "C1")]
    N["pool.ty.once.min"], N["pool.ty.once.max"] = num(min(r4)), num(max(r4))
    ty = s.groupby("generator")[["tau_y_rel_single", "tau_y_rel_once", "tau_y_rel_joint_ls", "tau_y_rel_joint_map"]].median()
    N["pool.syn.ty.single"] = pc(ty.tau_y_rel_single.mean(), 0)
    best = ty[["tau_y_rel_once", "tau_y_rel_joint_ls", "tau_y_rel_joint_map"]].values
    N["pool.syn.ty.best.min"], N["pool.syn.ty.best.max"] = pc(best.min()), pc(best.max())


def g_params():
    p = pd.read_csv(R / "param_errors" / "summary.csv")
    pri = p[p.method != "LS, 3 starts"].tau_y_large_plug
    ls = p[p.method == "LS, 3 starts"].tau_y_large_plug
    N["par.ty.big.min"], N["par.ty.big.max"] = pc(pri.min(), 0), pc(pri.max(), 0)
    N["par.ty.big.ls.min"], N["par.ty.big.ls.max"] = pc(ls.min(), 0), pc(ls.max(), 0)


def g_capacity():
    c = pd.read_csv(R / "capacity" / "summary.csv")
    post = pd.read_csv(R / "bayes_reference" / "param_mse.csv")
    lines = []
    for arch in ("1 x 64", "2 x 16", "2 x 64", "2 x 256", "3 x 64"):
        cells = []
        for n_ in (2500, 10000):
            q = c[(c.arch == arch) & (c.N == n_)].set_index("generator")
            cells.append(f"{q.loc['conf_noslip', 'param_mse_ratio']:.2f} / {q.loc['conf_slip', 'param_mse_ratio']:.2f}")
            cells.append(f"{pc(q.loc['conf_noslip', 'median'])} / {pc(q.loc['conf_slip', 'median'])}")
        w = int(c[(c.arch == arch) & (c.generator == "conf_noslip")].n_params.iloc[0])
        lines.append(f"{arch.replace(' x ', r' $\times$ ')}{' (this paper)' if arch == '2 x 64' else ''} & {big(w)} & "
                     + " & ".join(cells) + r" \\")
    (TAB / "table_capacity.tex").write_text("\n".join(lines) + "\n")
    N["_check.capacity"] = c.round(4).to_string(index=False)
    N["cap.w.min"], N["cap.w.max"] = sig(c.n_params.min(), 1), big(int(float(sig(c.n_params.max(), 2).replace("{,}", ""))))
    for n_, k in ((2500, "2500"), (10000, "10k")):
        q = c[c.N == n_]
        N[f"cap.excess.{k}.min"], N[f"cap.excess.{k}.max"] = pc(q.param_mse_ratio.min() - 1, 0), pc(q.param_mse_ratio.max() - 1, 0)
    spread = c.groupby(["generator", "N"])["median"].agg(lambda v: v.max() - v.min())
    N["cap.med.spread"] = num(100 * spread.max(), 1)
    assert c.param_mse_ratio.max() < 1.10 and spread.max() < 0.003, "network size now changes the result"


def g_noise():
    s = pd.read_csv(R / "noise_robustness" / "summary.csv").set_index(["generator", "scenario", "method"])
    name = {"as in training": "As assumed: Gaussian, 1\\%", "near-wall noise": "Larger near the wall (1\\% to 3\\%)",
            "heavy tails": "Heavy tails", "one outlier": "One reading off by 5\\%",
            "position error": "Radial positions off by 1\\% of $R$"}
    lines = []
    for sc, lab in name.items():
        cells = [f"{pc(s.loc[('conf_noslip', sc, m_), 'median'])} / {pc(s.loc[('conf_slip', sc, m_), 'median'])}"
                 for m_ in ("LS", "MAP, Gaussian prior", "Network")]
        lines.append(f"{lab} & " + " & ".join(cells) + r" \\")
    (TAB / "table_noise.tex").write_text("\n".join(lines) + "\n")
    p = pd.read_csv(R / "noise_robustness" / "paired.csv")
    N["_check.noise.paired"] = p.round(4).to_string(index=False)


def g_conv():
    """Numerical accuracy of the exact posterior (python -m src.posterior_convergence)."""
    c = json.loads((R / "bayes_reference" / "convergence_summary.json").read_text())
    ns, sl = c["conf_noslip"], c["conf_slip"]
    N["conv.n"], N["conv.quad.n"] = str(ns["n_profiles"]), str(ns["n_quadrature"])
    N["conv.repeat.max"] = pc(max(ns["repeat_max_dmean_over_sd"], sl["repeat_max_dmean_over_sd"]), 0)
    N["conv.repeat.med"] = pc(max(ns["repeat_median_dmean_over_sd"], sl["repeat_median_dmean_over_sd"]), 1)
    N["conv.sd.max"] = pc(max(ns["repeat_max_sd_ratio_dev"], sl["repeat_max_sd_ratio_dev"]), 0)
    N["conv.quad.mean"], N["conv.quad.sd"] = pc(ns["quad_max_dmean_over_sd"], 1), pc(ns["quad_max_sd_ratio_dev"], 1)
    worst = max(ns["repeat_max_dmean_over_sd"], sl["repeat_max_dmean_over_sd"], ns["stored_max_dmean_over_sd"],
                sl["stored_max_dmean_over_sd"], ns["quad_max_dmean_over_sd"])
    assert worst < 0.03, "the posterior reference is less accurate than the text says"
    N["conv.mse.effect"] = pc(0.03 ** 2, 1)        # an error of 3 % of a standard deviation, squared


def g_pinn():
    """The physics-informed network on the test profiles (python -m src.pinn_baseline sweep / run / refine)."""
    s = pd.read_csv(R / "pinn" / "summary.csv").set_index("method")
    sw = pd.read_csv(R / "pinn" / "lambda_sweep.csv")
    d = pd.read_csv(R / "pinn" / "per_case.csv")
    P, PP = "PINN", "PINN with the Gaussian prior"
    N["pinn.n"] = str(int(s.loc[P, "n"]))
    N["pinn.lam"] = f"{s.loc[P, 'lam']:g}"
    N["pinn.sweep.n"] = "24"
    N["pinn.sweep.spread"] = num(100 * (sw.median_err.max() - sw.median_err.min()), 1)
    N["pinn.med"], N["pinn.ls.med"] = pc(s.loc[P, "median"]), pc(s.loc["LS", "median"])
    N["pinn.tail"], N["pinn.ls.tail"] = pc(s.loc[P, "share_gt_10pct"], 0), pc(s.loc["LS", "share_gt_10pct"], 0)
    N["pinn.prior.med"], N["pinn.map.med"] = pc(s.loc[PP, "median"]), pc(s.loc["MAP fit", "median"])
    N["pinn.dist.med"] = pc(s.loc[P, "median_dist_pinn_to_fit"], 1)
    N["pinn.prior.dist.med"] = pc(s.loc[PP, "median_dist_pinn_to_fit"], 1)
    N["pinn.same"], N["pinn.prior.same"] = pc(s.loc[P, "share_within_1pct"], 0), pc(s.loc[PP, "share_within_1pct"], 0)
    N["pinn.time.s"] = f"{s.loc[P, 'median_time_s']:.0f}"
    N["pinn.ls.ms"] = f"{1e3 * s.loc['LS', 'median_time_s']:.0f}"
    N["pinn.time.ratio"] = sig(s.loc[P, "median_time_ratio"], 2)
    N["pinn.prior.time.ratio"] = sig(s.loc[PP, "median_time_ratio"], 2)
    ref = pd.read_csv(R / "bayes_reference" / "per_case.csv")
    ref = ref[(ref.generator == "conf_noslip") & ref.condition_id.isin(d.condition_id)]
    N["pinn.net.med"] = pc(ref[ref.method == "network (λ*)"].err_flowcurve_logrms.median())
    N["pinn.net.tail"] = pc((ref[ref.method == "network (λ*)"].err_flowcurve_logrms > 0.1).mean(), 0)
    # the PINN is a fit: it follows LS and the MAP fit, is not more accurate than either, and is far slower
    assert s.loc[P, "median_dist_pinn_to_fit"] < 0.005 and s.loc[PP, "median_dist_pinn_to_fit"] < 0.005
    assert s.loc[P, "median"] >= s.loc["LS", "median"] and s.loc[PP, "median"] >= s.loc["MAP fit", "median"]
    assert s.loc[P, "share_gt_10pct"] >= s.loc["LS", "share_gt_10pct"] and s.loc[P, "median_time_ratio"] > 100
    rf = pd.read_csv(R / "pinn" / "refine.csv")
    far = d[(~d.prior) & (d.dist_pinn_fit > 0.01)]
    assert len(rf) == len(far)
    N["pinn.far.n"] = str(len(far))
    N["pinn.far.worse"] = str(int((far.err_pinn > far.err_fit).sum()))
    N["pinn.refine.ok"] = str(int((rf.dist_pinn_fit < 0.01).sum()))
    assert (far.err_pinn > far.err_fit).mean() > 0.5 and (rf.dist_pinn_fit < 0.01).mean() < 0.5


def g_indep():
    """The exact posterior again by emcee and by quadrature on a grid (python -m src.posterior_check)."""
    s = pd.read_csv(R / "bayes_reference" / "independent_check_summary.csv")
    assert set(s.profiles) == {20} and len(s) == 3, "the independent check is not complete"
    N["ind.n"] = "20"
    N["ind.mean.max"] = pc(np.ceil(1000 * s.max_z.max()) / 1000, 1)
    N["ind.sd.max"] = pc(np.ceil(1000 * max(s.sd_ratio_max.max() - 1, 1 - s.sd_ratio_min.min())) / 1000, 1)
    N["ind.mean.med"] = pc(s.median_z.max(), 1)
    N["_check.indep"] = s.round(4).to_string(index=False)
    # the bound quoted in the text for all checks of the reference (3 % of a posterior standard deviation)
    assert s.max_z.max() < 0.03 and abs(s.sd_ratio_max.max() - 1) < 0.03 and abs(s.sd_ratio_min.min() - 1) < 0.03


def g_wronglaw():
    """Casson fluids estimated with the Herschel-Bulkley law (python -m src.wrong_law)."""
    s = pd.read_csv(R / "wrong_law" / "summary.csv").set_index("method")
    N["wl.n"] = str(int(s.n.iloc[0]))
    for k, m in (("net", "Network"), ("ls", "LS"), ("map", "MAP, Gaussian prior"), ("pm", "Posterior mean, exact prior"),
                 ("mode", "MAP, exact prior")):
        N[f"wl.{k}.med"], N[f"wl.{k}.tail"], N[f"wl.{k}.rms"] = pc(s.loc[m, "median"]), pc(s.loc[m, "share_gt_10pct"], 0), pc(s.loc[m, "rms"])
    N["_check.wronglaw"] = s.round(4).to_string()
    d = pd.read_csv(R / "wrong_law" / "per_case.csv")
    small = d[d.beta < 0.15].groupby("method").err.apply(lambda e: float(np.mean(e > 0.1)))
    large = d[d.beta > 0.3].groupby("method").err.apply(lambda e: float(np.mean(e > 0.1)))
    N["wl.map.tail.small"], N["wl.ls.tail.small"] = pc(small["MAP, Gaussian prior"], 0), pc(small["LS"], 0)
    N["wl.net.tail.small"] = pc(small["Network"], 0)
    N["wl.tail.large.max"] = pc(large.max(), 1)
    assert large.max() < 0.01 and small["MAP, Gaussian prior"] > 2 * small["Network"]
    # nearly all large errors of the two fits are small plugs
    for m in ("LS", "MAP, Gaussian prior"):
        q = d[(d.method == m) & (d.err > 0.1)]
        assert (q.beta < 0.15).mean() > 0.6 and (q.beta < 0.3).mean() > 0.95, m
    assert s.loc["MAP, exact prior", "share_gt_10pct"] < 0.6 * s.loc["MAP, Gaussian prior", "share_gt_10pct"]
    # with the wrong law the network keeps fewer large errors than either fit, and so does the exact posterior mean
    assert s.loc["Network", "share_gt_10pct"] < min(s.loc["LS", "share_gt_10pct"], s.loc["MAP, Gaussian prior", "share_gt_10pct"])
    assert s.loc["Posterior mean, exact prior", "share_gt_10pct"] < min(s.loc["LS", "share_gt_10pct"],
                                                                      s.loc["MAP, Gaussian prior", "share_gt_10pct"])
    assert abs(s.loc["Network", "median"] - s.loc["Posterior mean, exact prior", "median"]) < 0.005


def g_scaleup():
    """Networks in PyTorch up to a million simulations, flows of the sbi package, twenty initializations and twenty
    training sets (python -m src.scaleup regress / npe / seeds / trainsets / summary)."""
    G = ("conf_noslip", "conf_slip")
    s = pd.read_csv(R / "scaleup" / "summary.csv")
    reg = s[s.estimator == "regression network"].set_index(["generator", "arch", "N", "lam"]).sort_index()
    ex = s[s.estimator == "exact posterior mean"].set_index("generator")
    fl = pd.read_csv(R / "scaleup" / "npe_summary.csv").set_index(["generator", "estimator", "N"]).sort_index()
    flw = s[s.arch == "normalizing flow"].set_index(["generator", "estimator", "N"]).sort_index()

    def cell(fn):
        return " / ".join(fn(g) for g in G)

    small, large = "2 x 64", "res 6 x 512"
    lines = [rf"Exact posterior mean & -- & -- & 1.00 / 1.00 & {cell(lambda g: pc(ex.loc[g, 'median']))} & -- \\",
             r"\addlinespace"]
    for label, arch, n_, lam in (("Two layers of 64 units (ours)", small, 2500, 1.0), ("", small, 1_000_000, 1.0),
                                 (r"Residual, six layers of 512 units", large, 2500, 1.0), ("", large, 100_000, 1.0),
                                 ("", large, 1_000_000, 1.0), ("\\quad without the physics term", large, 1_000_000, 0.0)):
        w = big(reg.loc[(G[0], arch, n_, lam), "n_params"]) if label and not label.startswith("\\quad") else ""
        lines.append(rf"{label} & {w} & {big(n_)} & "
                     + cell(lambda g: num(reg.loc[(g, arch, n_, lam), "param_mse_ratio"])) + " & "
                     + cell(lambda g: pc(reg.loc[(g, arch, n_, lam), "median"])) + r" & -- \\")
    lines.append(r"\addlinespace")
    for label, key, n_ in (("Flow, defaults of sbi", "NPE, sbi defaults", 2500), ("", "NPE, sbi defaults", 100_000),
                           ("Spline flow", "NPE, spline flow", 1_000_000)):
        w = big(flw.loc[(G[0], key, n_), "n_params"]) if label else ""
        lines.append(rf"{label} & {w} & {big(n_)} & " + cell(lambda g: num(fl.loc[(g, key, n_), "param_mse_ratio"]))
                     + " & " + cell(lambda g: pc(fl.loc[(g, key, n_), "median_err_posterior_mean"])) + " & "
                     + cell(lambda g: pc(fl.loc[(g, key, n_), "cover90"], 0)) + r" \\")
    (TAB / "table_scaleup.tex").write_text("\n".join(lines) + "\n")
    N["_check.scaleup"] = s.round(4).to_string(index=False) + "\n" + fl.round(4).to_string()

    w_small, w_large = reg.loc[(G[0], small, 2500, 1.0), "n_params"], reg.loc[(G[0], large, 2500, 1.0), "n_params"]
    N["su.w.ratio"] = sig(w_large / w_small, 2)
    N["su.w.large"] = num(w_large / 1e6, 1)
    for g, sfx in zip(G, ("ns", "s")):
        r = lambda arch, n_, lam=1.0: reg.loc[(g, arch, n_, lam), "param_mse_ratio"]   # noqa: E731
        N[f"su.torch.ratio.{sfx}"] = num(r(small, 2500))
        N[f"su.small.1M.ratio.{sfx}"] = num(r(small, 1_000_000))
        N[f"su.large.2500.ratio.{sfx}"] = num(r(large, 2500))
        N[f"su.large.100k.ratio.{sfx}"] = num(r(large, 100_000))
        N[f"su.large.1M.ratio.{sfx}"] = num(r(large, 1_000_000))
        N[f"su.large.1M.lo.{sfx}"] = num(reg.loc[(g, large, 1_000_000, 1.0), "ratio_lo"])
        N[f"su.large.1M.hi.{sfx}"] = num(reg.loc[(g, large, 1_000_000, 1.0), "ratio_hi"])
        N[f"su.large.2500.excess.{sfx}"] = pc(r(large, 2500) - 1, 0)
        N[f"su.large.1M.lam0.ratio.{sfx}"] = num(r(large, 1_000_000, 0.0))
        N[f"su.large.1M.med.{sfx}"] = pc(reg.loc[(g, large, 1_000_000, 1.0), "median"])
        N[f"su.exact.med.{sfx}"] = pc(ex.loc[g, "median"])
        N[f"su.large.1M.dist.{sfx}"] = pc(reg.loc[(g, large, 1_000_000, 1.0), "median_dist_to_postmean"])
        for k, key, n_ in (("def.2500", "NPE, sbi defaults", 2500), ("def.100k", "NPE, sbi defaults", 100_000),
                           ("nsf.1M", "NPE, spline flow", 1_000_000)):
            q = fl.loc[(g, key, n_)]
            N[f"npe.{k}.ratio.{sfx}"], N[f"npe.{k}.cover.{sfx}"] = num(q.param_mse_ratio), pc(q.cover90, 0)
            N[f"npe.{k}.sd.{sfx}"], N[f"npe.{k}.med.{sfx}"] = num(q.sd_ratio), pc(q.median_err_posterior_mean)
    # the PyTorch copy of the paper's network reproduces the NumPy one
    mse = pd.read_csv(R / "bayes_reference" / "param_mse.csv").set_index(["generator", "estimator"]).ratio_to_posterior_mean
    for g in G:
        assert abs(reg.loc[(g, small, 2500, 1.0), "param_mse_ratio"] - mse[(g, "Network")]) < 0.03, "PyTorch copy differs"
    both = pd.concat([reg.reset_index()[["param_mse_ratio", "ratio_lo", "ratio_hi"]],
                      flw.reset_index()[["param_mse_ratio", "ratio_lo", "ratio_hi"]]], ignore_index=True)
    low = both.loc[both.param_mse_ratio.idxmin()]
    N["su.min.ratio"], N["su.min.hi"] = num(low.param_mse_ratio, 3), num(low.ratio_hi)
    # no estimator is below the exact posterior mean by more than chance on 500 test profiles allows
    assert (both.ratio_hi >= 1.0).all() and both.param_mse_ratio.min() > 0.99, "an estimator beats the posterior mean"
    for g in G:
        q = reg.loc[(g, large, 1_000_000, 1.0)]
        assert q.ratio_lo < 1.0 < q.ratio_hi and abs(q.param_mse_ratio - 1) < 0.01, "the large network is not at the minimum"
        # on 2500 simulations the large network is as far from the minimum as the small one
        assert reg.loc[(g, large, 2500, 1.0), "param_mse_ratio"] > 1.02
        assert abs(reg.loc[(g, large, 2500, 1.0), "param_mse_ratio"] - reg.loc[(g, small, 2500, 1.0), "param_mse_ratio"]) < 0.03
        assert reg.loc[(g, small, 1_000_000, 1.0), "param_mse_ratio"] < reg.loc[(g, small, 2500, 1.0), "param_mse_ratio"]
    # the flows: with the defaults of sbi further from the minimum than the regression networks on the same
    # simulations and with intervals that are too narrow without slip; the spline flow on a million at the minimum
    for g in G:
        d25, d100k, nsf = (fl.loc[(g, "NPE, sbi defaults", 2500)], fl.loc[(g, "NPE, sbi defaults", 100_000)],
                           fl.loc[(g, "NPE, spline flow", 1_000_000)])
        assert d25.param_mse_ratio > max(reg.loc[(g, small, 2500, 1.0), "param_mse_ratio"],
                                         reg.loc[(g, large, 2500, 1.0), "param_mse_ratio"]) + 0.05
        assert d100k.param_mse_ratio > reg.loc[(g, large, 100_000, 1.0), "param_mse_ratio"] + 0.05
        q = flw.loc[(g, "NPE, spline flow", 1_000_000)]
        assert q.ratio_lo < 1.0 < q.ratio_hi and abs(q.param_mse_ratio - 1) < 0.01 and abs(nsf.cover90 - 0.9) < 0.02
    assert max(fl.loc[(G[0], "NPE, sbi defaults", n_), "cover90"] for n_ in (2500, 100_000)) < 0.87
    N["su.large.1M.train.min"] = f"{reg.loc[(G[0], large, 1_000_000, 1.0), 'train_time_s'] / 60:.0f}"
    N["su.large.infer.us"] = f"{1e3 * reg.loc[(G[0], large, 1_000_000, 1.0), 'infer_ms_per_profile']:.0f}"

    v = pd.read_csv(R / "scaleup" / "seeds_summary.csv").set_index(["generator", "varied"])
    for g, sfx in zip(G, ("ns", "s")):
        q = v.loc[(g, "initialization")]
        N["seeds.n"] = str(int(q.n))
        N[f"seeds.one.min.{sfx}"], N[f"seeds.one.max.{sfx}"] = pc(q.one_min), pc(q.one_max)
        N[f"seeds.three.min.{sfx}"], N[f"seeds.three.max.{sfx}"] = pc(q.three_min), pc(q.three_max)
        N[f"seeds.mse.min.{sfx}"], N[f"seeds.mse.max.{sfx}"] = pc(q.mse_ratio_min - 1, 0), pc(q.mse_ratio_max - 1, 0)
        N[f"seeds.all.ratio.{sfx}"] = num(q.all_param_mse_ratio)
        q = v.loc[(g, "training set")]
        N["sets.n"] = str(int(q.n))
        N[f"sets.one.min.{sfx}"], N[f"sets.one.max.{sfx}"] = pc(q.one_min), pc(q.one_max)
        N[f"sets.mse.min.{sfx}"], N[f"sets.mse.max.{sfx}"] = pc(q.mse_ratio_min - 1, 0), pc(q.mse_ratio_max - 1, 0)
        assert q.mse_ratio_min > 1.0 and v.loc[(g, "initialization"), "mse_ratio_min"] > 1.0


def g_scaling():
    """The compact form of the yield-stress bound, Eq. (scaling), against the exact Cramer-Rao bound, and the bound for
    two pressure gradients (results/expert/design_bound.csv)."""
    from src.identifiability import crlb
    dev = {8: [], 24: [], 96: []}
    for n in np.linspace(0.36, 0.70, 8):
        for m in dev:
            for b in np.linspace(0.05, 0.5, 10):
                exact = crlb(b, n, m, noise=0.01, layout="uniform", noise_ref="uc")["tau_y_rel_sd"]
                dev[m].append(17 * (1 - b) * 0.01 / (n * b * np.sqrt(m)) / exact - 1)
    dense = max(np.abs(dev[24]).max(), np.abs(dev[96]).max())
    assert dense < 0.10 and np.abs(dev[8]).max() < 0.26, "the scaling law no longer matches the bound"
    N["scal.dev.dense"], N["scal.dev.m8"] = "10", pc(np.ceil(100 * np.abs(dev[8]).max()) / 100, 0)
    for m in (8, 96):                       # plug radius at which Eq. (scaling) gives 10 %, n = 0.55, s = 1 %
        r = 17 * 0.01 / (0.10 * 0.55 * np.sqrt(m))
        N[f"scal.beta10.m{m}"] = num(r / (1 + r), 2)
    d = pd.read_csv(R / "expert" / "design_bound.csv")
    two = d[(d.profiles == 2) & (d.beta2 - d.beta1 >= 0.2 - 1e-9)]
    one = d[(d.profiles == 1) & (d.beta1 <= 0.3)]
    assert two.rel_sd_tau_y.max() < 0.10 and one.rel_sd_tau_y.min() > 0.19
    N["scal.pair.max"], N["scal.single.min"] = "10", pc(np.floor(100 * one.rel_sd_tau_y.min()) / 100, 0)


def g_measdense():
    """Measured profiles at 24 and 48 points and on the digitized points themselves (python -m src.measured_dense)."""
    d = pd.read_csv(R / "measured_dense" / "by_fluid.csv").set_index(["method", "fluid", "input"])
    sa = pd.read_csv(R / "measured_dense" / "synthetic_agreement.csv").set_index(["model", "m"])
    SN, MS, LSS, PM = "Slip network", "MAP, slip model", "LS, slip model", "Exact posterior mean, slip model"
    A, C = ["F1", "F2", "F3"], ["C1", "C2", "C3"]

    def v(meth, f, inp, col="err"):
        return float(d.loc[(meth, f, inp), col]) if (meth, f, inp) in d.index else np.nan
    errA = [v(m_, f, i_) for m_ in (SN, MS, LSS, PM) for f in A for i_ in ("m8", "m24", "m48", "native")]
    errA = [e for e in errA if np.isfinite(e)]
    N["dm.A.min"], N["dm.A.max"] = pc(min(errA)), pc(max(errA))
    N["dm.net.A24.min"], N["dm.net.A24.max"] = rng_([v(SN, f, "m24") for f in A])
    N["dm.map.C1.m8"], N["dm.map.C1.m24"] = pc(v(MS, "C1", "m8")), pc(v(MS, "C1", "m24"))
    N["dm.dist.A24.min"], N["dm.dist.A24.max"] = rng_([v(PM, f, "m24", "dist_network") for f in A])
    N["dm.dist.A48.min"], N["dm.dist.A48.max"] = rng_([v(PM, f, "m48", "dist_network") for f in A])
    N["dm.dist.C24.min"], N["dm.dist.C24.max"] = rng_([v(PM, f, "m24", "dist_network") for f in C])
    N["dm.syn.m8"], N["dm.syn.m24"], N["dm.syn.m48"] = (pc(sa.loc[("slip", 24), "dist_network_m8_median"]),
                                                       pc(sa.loc[("slip", 24), "dist_network_median"]),
                                                       pc(sa.loc[("slip", 48), "dist_network_median"]))
    N["dm.syn.p90.m24"] = pc(sa.loc[("slip", 24), "dist_network_p90"])
    # the distance from exact Bayes grows with the number of points, on measured and on simulated profiles
    assert all(v(PM, f, "m24", "dist_network") > v(PM, f, "m8", "dist_network") for f in A + C)
    assert sa.loc[("slip", 48), "dist_network_median"] > sa.loc[("slip", 24), "dist_network_m8_median"]
    lab = {"m8": "8", "m24": "24", "m48": "48", "native": "all"}
    lines = []
    for meth, name in ((SN, "Slip network"), (MS, "MAP fit, slip model"), (LSS, "LS, slip model"),
                       (PM, "Exact posterior mean, slip model")):
        for k, inp in enumerate(("m8", "m24", "m48", "native")):
            cells = []
            for f in FL:
                e = v(meth, f, inp)
                bad = meth == PM and f in ("P1", "P2")     # outside the velocity range of the prior: no reference
                cells.append("--" if (not np.isfinite(e) or bad) else pc(e))
            if all(c == "--" for c in cells):
                continue
            lines.append(f"{name if k == 0 else ''} & {lab[inp]} & " + " & ".join(cells) + r" \\")
        lines.append(r"\addlinespace")
    cells = {inp: [("--" if not np.isfinite(v(PM, f, inp, "dist_network")) or f in ("P1", "P2") else pc(v(PM, f, inp, "dist_network")))
                   for f in FL] for inp in ("m8", "m24", "m48")}
    for k, inp in enumerate(("m8", "m24", "m48")):
        lines.append(f"{'Network to exact posterior' if k == 0 else ''} & {lab[inp]} & " + " & ".join(cells[inp]) + r" \\")
    (TAB / "table_measured_dense.tex").write_text("\n".join(lines) + "\n")


def g_ductslip():
    """Square duct with power-law wall slip, four unknown shape parameters (python -m src.duct_slip_study ...)."""
    D = R / "duct_slip"
    s = pd.read_csv(D / "summary.csv").set_index(["method", "subset"])
    pr = pd.read_csv(D / "paired.csv").set_index(["a", "b", "subset"])
    tm = pd.read_csv(D / "timing.csv").set_index("method")
    be = pd.read_csv(D / "breakeven.csv").set_index(["more_offline", "less_offline"])
    tc = pd.read_csv(D / "table_cost.csv").set_index("nodes_per_parameter")
    ec = pd.read_csv(D / "emulator_check.csv")
    cv = pd.read_csv(D / "convergence.csv")
    SOL, ALL, SUB = "MAP, solver, start at the box centre", "all test", "solver subset"
    net = lambda n_: f"Network, N = {n_}"                       # noqa: E731
    emu = lambda n_: f"MAP, emulator, N = {n_}, 1 start"        # noqa: E731
    N["ds.n.test"], N["ds.n.solver"] = str(int(s.loc[(net(2500), ALL), "n"])), str(int(s.loc[(SOL, SUB), "n"]))
    N["ds.prior.med"] = pc(s.loc[("Prior mean (no data)", ALL), "median"], 0)
    for n_ in (2500, 10000, 20000):
        N[f"ds.net.med.{n_}"], N[f"ds.emu.med.{n_}"] = pc(s.loc[(net(n_), ALL), "median"]), pc(s.loc[(emu(n_), ALL), "median"])
        d = pr.loc[(net(n_), emu(n_), ALL)]
        N[f"ds.diff.{n_}"] = num(100 * d.diff_of_medians, 1)
        N[f"ds.diff.lo.{n_}"], N[f"ds.diff.hi.{n_}"] = (num(100 * d.diff_of_medians_lo, 1).replace("-", "$-$"),
                                                       num(100 * d.diff_of_medians_hi, 1))
        N[f"ds.be.net.{n_}"] = sig(be.loc[(net(n_), SOL), "breakeven_profiles"], 2)
        same = pr.loc[(emu(n_), f"MAP, emulator, N = {n_}, 3 starts", ALL), "share_same_estimate"]
        assert same == 1.0, "one start no longer equals three starts for the emulator fit"
    N["ds.net.tail.20000"], N["ds.emu.tail.20000"] = pc(s.loc[(net(20000), ALL), "share_gt_10pct"]), pc(s.loc[(emu(20000), ALL), "share_gt_10pct"])
    N["ds.sol.med"], N["ds.emu.sub.med"] = pc(s.loc[(SOL, SUB), "median"]), pc(s.loc[(emu(2500), SUB), "median"])
    N["ds.net.ms"] = num(tm.loc[net(10000), "ms_per_profile"], 2)
    N["ds.emu.ms"] = f"{tm.loc[emu(2500), 'ms_per_profile']:.0f}"
    N["ds.sol.s"] = num(tm.loc[SOL, "ms_per_profile"] / 1e3, 2)
    N["ds.sol.calls"] = f"{tm.loc[SOL, 'solver_calls_per_profile']:.0f}"
    N["ds.cold.ms"] = f"{tm.loc[SOL, 'ref_cold_solve_ms']:.0f}"
    N["ds.solves.2500"], N["ds.solves.10000"] = big(int(tm.loc[net(2500), "offline_solves"])), big(int(tm.loc[net(10000), "offline_solves"]))
    N["ds.be.emu.2500"] = sig(be.loc[(emu(2500), SOL), "breakeven_profiles"], 2)
    N["ds.be.equal"] = sig(be.loc[(net(10000), emu(2500)), "breakeven_profiles"], 2)
    N["ds.table.solves"], N["ds.table.h"] = big(int(tc.loc[20, "solves"])), num(tc.loc[20, "cpu_hours_generation"], 1)
    N["ds.table.ratio"] = f"{tc.loc[20, 'solves'] / tm.loc[net(2500), 'offline_solves']:.0f}"
    e = ec[(ec.N_train == 2500) & ec.heldout.str.startswith("validation") & ec.error.str.startswith("largest")].iloc[0]
    N["ds.emuerr.med"], N["ds.emuerr.p95"] = pc(e["median"], 2), pc(e["p95"], 2)
    N["ds.medae.phi"], N["ds.medae.q"] = num(s.loc[(emu(2500), ALL), "medae_phi"], 2), num(s.loc[(emu(2500), ALL), "medae_q"], 2)
    N["ds.mesh.typ"] = pc(cv[cv.B <= 0.6].mesh28_vs_42.max(), 1)
    N["ds.mesh.worst"] = pc(cv.mesh28_vs_42.max(), 1)
    # the statements of the text: the network is worse at 2500 and not better later; the emulator fit equals the solver fit
    assert pr.loc[(net(2500), emu(2500), ALL), "diff_of_medians_lo"] > 0
    assert all(pr.loc[(net(n_), emu(n_), ALL), "diff_of_medians"] > 0 for n_ in (10000, 20000))
    d = pr.loc[(emu(2500), SOL, SUB)]
    assert d.diff_of_medians_lo < 0 < d.diff_of_medians_hi and abs(d.diff_of_medians) < 0.002
    assert s.loc[(net(10000), ALL), "median"] > s.loc[(emu(2500), ALL), "median"]


def g_digit_yield():
    """Digitization uncertainty and the yield stress of single profiles (python -m src.sensitivity yield)."""
    S = R / "sensitivity"
    by = {k: pd.read_csv(S / f"digitization_mc_yield{t}_by_fluid.csv").set_index("material_id")
          for k, t in (("norm", ""), ("unif", "_uniform"), ("wall", "_wall20"))}
    for f in ("F1", "F2", "F3", "P2"):
        N[f"dg.between.{f}"] = num(by["norm"].loc[f, "sd_between_profiles"], 2)
        for k in by:
            N[f"dg.sd.{k}.{f}"] = num(by[k].loc[f, "sd_from_digitization"], 2)
    # what the text says: for F1 and F2 the reading uncertainty gives about as much scatter as there is between the
    # profiles; for F3 and P2 clearly less
    for f in ("F1", "F2"):
        assert by["unif"].loc[f, "sd_from_digitization"] > 0.65 * by["unif"].loc[f, "sd_between_profiles"], f
        assert by["norm"].loc[f, "sd_from_digitization"] > 0.95 * by["norm"].loc[f, "sd_between_profiles"], f
    for f in ("F3", "P2"):
        assert by["norm"].loc[f, "sd_from_digitization"] < 0.65 * by["norm"].loc[f, "sd_between_profiles"], f
    lo = min(by["unif"].loc[f, "sd_from_digitization"] for f in ("F1", "F2", "F3", "P2"))
    hi = max(by["norm"].loc[f, "sd_from_digitization"] for f in ("F1", "F2", "F3", "P2"))
    N["dg.sd.all.min"], N["dg.sd.all.max"] = num(lo, 1), num(hi, 1)
    per = pd.read_csv(S / "digitization_mc_yield_per_draw.csv.gz")
    N["dg.n.draws"] = str(int(per.draw.max() + 1))
    from src.sensitivity import real_profiles                 # the uncertainty itself, relative to the centreline velocity
    u = pd.DataFrame([dict(fluid=q["material_id"], rel=float(np.sqrt(np.mean(q["unc"] ** 2)) / np.max(np.abs(q["u"]))))
                      for q in real_profiles()])
    a = u[u.fluid.str.startswith("F")]
    N["dg.unc.A.min"], N["dg.unc.A.max"], N["dg.unc.A.med"] = pc(a.rel.min(), 1), pc(a.rel.max(), 1), pc(a.rel.median(), 1)
    for f in ("F1", "F2", "F3", "P2"):
        N[f"dg.unc.{f}"] = pc(u[u.fluid == f].rel.median(), 1)
    assert N["dg.unc.F1"] == N["dg.unc.F2"], "the text gives one value for F1 and F2"
    # the single profile of P1, and the largest share of the scatter between profiles that the perturbation gives
    for k, t in (("norm", ""), ("unif", "_uniform"), ("wall", "_wall20")):
        q = pd.read_csv(S / f"digitization_mc_yield{t}_per_profile.csv").set_index("material_id")
        N[f"dg.sd.{k}.P1"] = num(q.loc["P1", "sd"], 2)
    share = [by[k].loc[f, "sd_from_digitization"] / by[k].loc[f, "sd_between_profiles"] for k in ("norm", "unif") for f in ("F3", "P2")]
    N["dg.share.min"], N["dg.share.max"] = num(min(share), 1), num(max(share), 1)
    # data set B: centreline velocities beyond the upper limit of the prior (1 m/s)
    uc = [float(np.max(np.abs(q["u"]))) for q in real_profiles() if q["lab"] == "lab 2"]
    fast = [v for v in uc if v > 1.0]
    assert len(uc) == 4 and len(fast) == 3
    N["dataB.fast.min"], N["dataB.fast.max"] = num(min(fast), 1), num(max(fast), 1)
    # flow-curve error of the least-squares fits to all digitized points, data set A
    dn = pd.read_csv(R / "measured_dense" / "by_fluid.csv")
    e = dn[(dn.method == "LS, slip model") & (dn.input == "native") & dn.fluid.isin(["F1", "F2", "F3"])].err
    N["ys.fc.lsall.A.min"], N["ys.fc.lsall.A.max"] = pc(e.min(), 0), pc(e.max(), 0)


def g_yieldscatter():
    """Yield stress from single measured profiles over the rheometer value (the data of fig_yieldstress), and the
    bound when the slip velocity is a fourth unknown."""
    from src.paper_figures import _yield_ratios, slip_bound
    from src.identifiability import crlb
    r = _yield_ratios()

    def num(v, d=2):                      # a yield stress of zero is written as 0, not 0.00
        return "0" if abs(float(v)) < 0.005 else f"{float(v):.{d}f}"
    for f in ("F1", "F2", "F3", "C1"):
        for key in ("ls8", "lsall"):
            q = r[(r.series == key) & (r.fluid == f)].ratio
            N[f"ys.{f}.{key}.min"], N[f"ys.{f}.{key}.max"] = num(q.min(), 2), num(q.max(), 2)
    A = r[r.fluid.isin(["F1", "F2", "F3"])]
    N["ys.A.n"] = str(len(A[A.series == "ls8"]))
    for key in ("ls8", "lsall"):
        q = A[A.series == key].ratio
        N[f"ys.A.{key}.low"] = str(int((q < 0.5).sum()))          # less than half the rheometer value
        N[f"ys.A.{key}.zero"] = str(int((q < 0.05).sum()))        # no yield stress at all
        N[f"ys.A.{key}.min"], N[f"ys.A.{key}.max"] = num(q.min(), 2), num(q.max(), 2)
    q = A[A.series == "net8"].ratio
    N["ys.A.net8.min"], N["ys.A.net8.max"] = num(q.min(), 2), num(q.max(), 2)
    dn = pd.read_csv(R / "measured_dense" / "per_profile.csv")
    dn = dn[(dn.input == "native") & (dn.method == "LS, slip model")]
    N["ys.A.points.min"], N["ys.A.points.max"] = (str(int(v)) for v in (dn[dn.set == "A"].n_points.min(), dn[dn.set == "A"].n_points.max()))
    N["ys.all.points.min"], N["ys.all.points.max"] = str(int(dn.n_points.min())), str(int(dn.n_points.max()))
    by = pd.read_csv(R / "measured" / "by_fluid.csv").set_index(["method", "fluid"])
    fc = [float(by.loc[("LS, slip model", f), "err"]) for f in ("F1", "F2", "F3")]
    N["ys.fc.ls.A.min"], N["ys.fc.ls.A.max"] = pc(min(fc)), pc(max(fc))
    # how the eight-point errors compare with the bound, and how often a fit ends on a side of its parameter box
    l8 = r[r.series == "ls8"]
    q = (l8.ratio - 1).abs().values / np.array([slip_bound(v, 8) for v in l8.beta])
    N["ys.errbound.med"], N["ys.errbound.exceed"] = num(np.median(q), 2), str(int((q > 1).sum()))
    pp = pd.read_csv(R / "measured" / "per_profile.csv")
    ls = pp[pp.method == "LS, slip model"]
    N["ys.box.n"] = str(int(ls.on_bound.sum()))
    c1 = ls[ls.fluid == "C1"]
    N["ys.C1.betahat.min"], N["ys.C1.betahat.max"] = num((c1.tau_y_hat / c1.tau_w).min(), 2), num((c1.tau_y_hat / c1.tau_w).max(), 2)
    N["ys.resid.med"] = pc(ls.misfit.median(), 1)
    for f in ("F2", "F3", "C1"):                               # largest over smallest estimate within one fluid
        g = l8[l8.fluid == f].ratio
        N[f"ys.{f}.spread"] = num(g.max() / g.min(), 1)
    N["ys.spread.max"] = max(N["ys.F2.spread"], N["ys.F3.spread"], key=float)
    lsr = ls.assign(ratio=ls.tau_y_hat / ls.tau_y_ref)
    for f in ("F2", "F3"):                                     # the text says that these four fits end inside the box
        g = lsr[lsr.fluid == f]
        assert not bool(g.loc[g.ratio.idxmin(), "on_bound"]) and not bool(g.loc[g.ratio.idxmax(), "on_bound"]), f
    byf = pd.read_csv(R / "measured" / "by_fluid.csv").set_index(["method", "fluid"])
    for f in ("F2", "F3"):
        N[f"ys.fc.ls.{f}"] = pc(float(byf.loc[("LS, slip model", f), "err"]))
    # the exact bound on the yield stress for n = 0.55 and 1 % noise: its minimum over the plug radius, and the plug
    # radius at which it falls to 10 % and to 20 %
    grid = np.linspace(0.03, 0.9, 871)
    for m in (8, 96):
        b = np.array([crlb(v, 0.55, m, layout="uniform", noise_ref="uc").get("tau_y_rel_sd", np.nan) for v in grid])
        N[f"crb.m{m}.min"] = pc(np.nanmin(b), 1 if m == 8 else 1)
        for lev in (10, 20):
            ok = grid[b <= lev / 100]
            N[f"crb.m{m}.beta{lev}"] = num(ok.min(), 2) if len(ok) else "none"
            N[f"crb.m{m}.beta{lev}.top"] = num(ok.max(), 2) if len(ok) else "none"
    # shift of the least-squares yield stress under a systematic 1 % departure of the least favourable shape
    from src.identifiability import worst_shift
    for m in (8, 96):
        lin, up = worst_shift(0.3, 0.55, m)
        _, down = worst_shift(0.3, 0.55, m, sign=-1.0)
        assert down < -0.999, down                             # the text says that the opposite sign removes the yield stress
        N[f"sys.b03.m{m}.up"], N[f"sys.b03.m{m}.lin"] = pc(up, 0), pc(lin, 0)
    # errors of the single-profile LS yield stress, all 35 profiles
    e = (r[r.series == "ls8"].ratio - 1).abs()
    N["ys.err.ls8.min"], N["ys.err.ls8.max"] = pc(e.min(), 0), pc(e.max(), 0)
    N["ys.err.ls8.gt20"] = str(int((e > 0.2).sum()))
    N["ys.n.profiles"] = str(len(e))
    # the bound with slip as a fourth unknown (n = 0.5, phi = 0.5, 1 % noise), against the bound without slip
    for b, tag in ((0.3, "b03"), (0.5, "b05")):
        N[f"ys.bound.noslip.{tag}.m8"] = pc(crlb(b, 0.55, 8, layout="uniform", noise_ref="uc")["tau_y_rel_sd"], 0)
        N[f"ys.bound.slip.{tag}.m8"] = pc(slip_bound(b, 8), 0)
        N[f"ys.bound.slip.{tag}.m96"] = pc(slip_bound(b, 96), 0)


GROUPS = [g_yieldscatter, g_digit_yield, g_conv, g_pinn, g_indep, g_wronglaw, g_scaleup, g_scaling, g_measdense, g_ductslip, g_basic, g_refcheck, g_crlb, g_table2, g_budget, g_grid, g_wide, g_duct, g_measured, g_layout, g_sens, g_detect, g_uq, g_pool,
          g_params, g_capacity, g_noise]


# ---------------------------------------------------------------------------------------------------- output
def write_numbers():
    lines = ["%% Generated by `python -m src.paper_numbers` from the files under results/. Do not edit.", r"\makeatletter"]
    for k in sorted(N):
        if not k.startswith("_"):
            lines.append(rf"\@namedef{{nm@{k}}}{{{N[k]}}}")
    lines.append(r"\makeatother")
    (J / "numbers.tex").write_text("\n".join(lines) + "\n")
    (J / "numbers_text.json").write_text(json.dumps(N, indent=1, sort_keys=True))


def main(argv=None):
    for g in GROUPS:
        group(g)
    write_numbers()
    print(f"{len([k for k in N if not k.startswith('_')])} numbers written to {J / 'numbers.tex'}")
    for name, err in MISSING:
        print(f"  pending group {name}: {err[:160]}")
    if MISSING:
        raise SystemExit("A result file is missing or a check of the results no longer holds (see above).")


if __name__ == "__main__":
    main()
