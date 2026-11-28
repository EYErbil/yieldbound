"""Predicted uncertainty for the amortized estimators (post hoc; analysis plan fixed before it was run).

python -m src.uq train      # variance networks for the no-slip and slip networks
python -m src.uq evaluate   # calibration on the Table 2 test sets and coverage of the rheometer on measured profiles

Two-stage heteroscedastic model. The mean is the paper's network (physics loss lambda*, three seeds averaged in theta),
unchanged. A second network of the same architecture predicts the full covariance of the parameter error from the same
inputs, through a Cholesky factor L (log-diagonal s_k and off-diagonal entries), Sigma = L L^T in standardized units
d_k = (theta_k - theta_hat_k) / sd_k. It is trained with the Gaussian negative log-likelihood
    NLL = |L^-1 d|^2 / 2 + sum_k s_k
(the parameters are strongly correlated, e.g. n and kappa, so a diagonal model would give flow-curve bands far too wide)
on 10,000 fresh simulations from the training prior (not the mean network's own training set, whose residuals are
optimistically small), with early stopping on the original validation set.

Evaluation: coverage of central 50 % and 90 % intervals for theta and, by sampling theta ~ N(theta_hat, sigma^2) within
the parameter box, for the flow curve; predicted sigma against the exact posterior standard deviation (importance
sampling, src/bayes_reference.py); on measured profiles, the fraction of the rheometer flow curve inside the predicted
90 % band.
"""
import argparse
import time

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT, derive_rng, load_config
from src.consistency_check import X8, load_nets, real_inputs
from src.data import load_observations
from src.generalization import draw_conditions, make_obs
from src.metrics import wall_shear_rate
from src.mlp import MLP, Adam, Standardizer, features
from src.models import theta_columns

OUT = ROOT / "results" / "uq"
CK = ROOT / "checkpoints" / "uq"
NOISE = 0.01
N_POOL = 10000
Z50, Z90 = 0.6745, 1.6449
GEN = {"conf_noslip": "noslip", "conf_slip": "slip"}


def mean_theta(nets, x, U, R):
    X, _, _ = features(x, U, R)
    return np.mean([net.forward(std(X))[0] for net, std in nets], axis=0), X


def chol(out, P):
    """Network output (B, P + P(P-1)/2) -> lower-triangular L (B, P, P): exp(log-diagonal) and off-diagonals."""
    B = out.shape[0]
    L = np.zeros((B, P, P))
    di = np.arange(P)
    L[:, di, di] = np.exp(out[:, :P])
    il = np.tril_indices(P, -1)
    L[:, il[0], il[1]] = out[:, P:]
    return L


def nll_grad(out, d):
    """Gaussian NLL with Sigma = L L^T; returns (mean loss, dNLL/d out) for the batch."""
    B, P = d.shape
    L = chol(out, P)
    w = np.linalg.solve(L, d[:, :, None])[:, :, 0]               # L^-1 d
    loss = np.mean(0.5 * np.sum(w * w, axis=1) + np.sum(out[:, :P], axis=1))
    v = np.linalg.solve(np.transpose(L, (0, 2, 1)), w[:, :, None])[:, :, 0]   # L^-T w
    gL = -v[:, :, None] * w[:, None, :]                             # dNLL/dL (full), use the lower triangle
    di = np.arange(P)
    g = np.empty_like(out)
    g[:, :P] = gL[:, di, di] * L[:, di, di] + 1.0
    il = np.tril_indices(P, -1)
    g[:, P:] = gL[:, il[0], il[1]]
    return loss, g / B


def train_var(name, verbose=True):
    cfg = load_config(f"configs/{name}.yaml")
    model = GEN[name]
    nets = load_nets(name)
    tr_full = load_observations(cfg, "train", 8, NOISE)
    th_sd = tr_full.conds[theta_columns(model)].values.std(0)
    pool = make_obs(cfg, draw_conditions(cfg, N_POOL, derive_rng(cfg["seed"], "uq_pool"), f"uq{name}"), "uq_obs")
    va = load_observations(cfg, "val", 8, NOISE)
    sets = {}
    for k, o in (("train", pool), ("val", va)):
        th_hat, X = mean_theta(nets, X8, o.u_noisy, o.conds.R.values)
        d = (o.conds[theta_columns(model)].values - th_hat) / th_sd
        sets[k] = (X, d)
    std = Standardizer(sets["train"][0])
    P = len(th_sd)
    Q = P * (P - 1) // 2
    rng_i, rng_b = derive_rng(cfg["seed"], "uq_init"), derive_rng(cfg["seed"], "uq_batches")
    net = MLP(sets["train"][0].shape[1], cfg["mlp"]["hidden"], np.r_[np.full(P, -6.0), np.full(Q, -5.0)],
              np.r_[np.full(P, 2.0), np.full(Q, 5.0)], rng_i)
    opt = Adam(net.params(), lr=cfg["mlp"]["lr"])
    Xtr, dtr = std(sets["train"][0]), sets["train"][1]
    Xva, dva = std(sets["val"][0]), sets["val"][1]
    best, state, wait, t0 = np.inf, net.get_state(), 0, time.perf_counter()
    for epoch in range(cfg["mlp"]["max_epochs"]):
        perm = rng_b.permutation(len(Xtr))
        for i in range(0, len(perm), cfg["mlp"]["batch_size"]):
            idx = perm[i:i + cfg["mlp"]["batch_size"]]
            s, cache = net.forward(Xtr[idx])
            _, g = nll_grad(s, dtr[idx])
            gW, gb = net.backward(g, cache)
            opt.step(net.params(), gW + gb)
        lv, _ = nll_grad(net.forward(Xva)[0], dva)
        if lv < best - 1e-6:
            best, state, wait = lv, net.get_state(), 0
        else:
            wait += 1
            if wait >= cfg["mlp"]["patience"]:
                break
    net.set_state(state)
    CK.mkdir(parents=True, exist_ok=True)
    np.savez(CK / f"var_{name}.npz", *net.get_state(), lo=net.lo, hi=net.hi, std_mu=std.mu, std_sd=std.sd, th_sd=th_sd)
    if verbose:
        print(f"{name}: variance network, best val NLL {best:.3f}, {epoch + 1} epochs, "
              f"{time.perf_counter() - t0:.0f} s", flush=True)


def load_var(name):
    z = np.load(CK / f"var_{name}.npz")
    params = [z[f"arr_{i}"] for i in range(len([k for k in z.files if k.startswith("arr_")]))]
    net = MLP.__new__(MLP)
    nW = len(params) // 2
    net.W, net.b, net.lo, net.hi = params[:nW], params[nW:], z["lo"], z["hi"]
    std = Standardizer.__new__(Standardizer)
    std.mu, std.sd = z["std_mu"], z["std_sd"]
    return net, std, z["th_sd"]


def predict(name, U, R, nets=None, var=None, full=False):
    """theta_hat (B, d) and sigma (B, d) in theta units; with full=True also the covariance (B, d, d)."""
    nets = nets or load_nets(name)
    vnet, vstd, th_sd = var or load_var(name)
    th, X = mean_theta(nets, X8, U, R)
    L = chol(vnet.forward(vstd(X))[0], len(th_sd)) * th_sd[None, :, None]
    C = L @ np.transpose(L, (0, 2, 1))
    sig = np.sqrt(np.einsum("bii->bi", C))
    return (th, sig, C) if full else (th, sig)


def flow_band(th, C, tw, ty_ref, K_ref, n_ref, box, rng, n_samp=400, level=0.90):
    """Pointwise coverage of the reference flow curve by the predicted central band, on the reference's scoring range
    (two decades below its wall shear rate). Also returns the band's mean half-width in log stress."""
    lo, hi = np.array([b[0] for b in box]), np.array([b[1] for b in box])
    gw = wall_shear_rate(ty_ref, K_ref, n_ref, tw)
    gd = gw * 10.0 ** np.linspace(-2, 0, 50)
    t_ref = np.log(ty_ref + K_ref * gd ** n_ref)
    S = rng.multivariate_normal(th, C, size=n_samp, method="cholesky")[:, :3]
    S = np.clip(S, lo[:3], hi[:3])
    ty, K, n = S[:, 0] * tw, np.exp(S[:, 2]) * tw, S[:, 1]
    T = np.log(ty[:, None] + K[:, None] * gd[None, :] ** n[:, None])
    a = (1 - level) / 2
    ql, qh = np.quantile(T, [a, 1 - a], axis=0)
    return float(np.mean((t_ref >= ql) & (t_ref <= qh))), float(np.mean(qh - ql) / 2)


def evaluate():
    OUT.mkdir(parents=True, exist_ok=True)
    post = pd.read_csv(ROOT / "results" / "bayes_reference" / "posterior_theta.csv")
    rows, summ = [], []
    for name, model in GEN.items():
        cfg = load_config(f"configs/{name}.yaml")
        box = [cfg["theta_box"][k] for k in theta_columns(model)]
        te = load_observations(cfg, "test", 8, NOISE)
        c = te.conds
        th, sig, C = predict(name, te.u_noisy, c.R.values, full=True)
        tru = c[theta_columns(model)].values
        z = (tru - th) / sig
        p = post[post.generator == name].set_index("condition_id").loc[c.condition_id]
        rng = derive_rng(20261029, "uq_band", name)
        cov_fc, half = zip(*[flow_band(th[i], C[i], c.tau_w.values[i], c.tau_y.values[i], c.K.values[i], c.n.values[i],
                                       box, rng) for i in range(len(c))])
        err = ph.physical_from_theta(th[:, 0], th[:, 1], th[:, 2], c.tau_w.values)
        from src.metrics import flow_curve_log_rms
        e_fc = flow_curve_log_rms(*err, c.tau_y.values, c.K.values, c.n.values, c.tau_w.values)
        d = pd.DataFrame(dict(generator=name, condition_id=c.condition_id, beta=c.beta, err_fc=e_fc,
                              band_cov90=cov_fc, band_halfwidth=half))
        for k, col in enumerate(("beta", "n", "kappa")):
            d[f"z_{col}"] = z[:, k]
            d[f"sig_{col}"] = sig[:, k]
            d[f"post_sd_{col}"] = p[f"sd_{col}"].values
        rows.append(d)
        s = dict(generator=name)
        for col in ("beta", "n", "kappa"):
            s[f"cov50_{col}"] = float(np.mean(np.abs(d[f"z_{col}"]) <= Z50))
            s[f"cov90_{col}"] = float(np.mean(np.abs(d[f"z_{col}"]) <= Z90))
            s[f"median_sig_over_postsd_{col}"] = float(np.median(d[f"sig_{col}"] / d[f"post_sd_{col}"]))
            s[f"spearman_sig_postsd_{col}"] = float(pd.Series(d[f"sig_{col}"]).corr(d[f"post_sd_{col}"],
                                                                                     method="spearman"))
        s["band90_mean_pointwise_coverage"] = float(np.mean(cov_fc))
        s["spearman_halfwidth_error"] = float(pd.Series(half).corr(pd.Series(e_fc), method="spearman"))
        summ.append(s)
        print(name, {k: round(v, 3) for k, v in s.items() if k != "generator"}, flush=True)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "synthetic_per_case.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "synthetic_summary.csv", index=False)

    # measured profiles: both networks, raw inputs
    real = real_inputs()
    nets = {n_: load_nets(n_) for n_ in GEN}
    var = {n_: load_var(n_) for n_ in GEN}
    out = []
    for name, model in GEN.items():
        cfg = load_config(f"configs/{name}.yaml")
        box = [cfg["theta_box"][k] for k in theta_columns(model)]
        rng = derive_rng(20261029, "uq_real", name)
        for p_ in real:
            th, sig, C = predict(name, p_["u"][None, :], np.array([p_["R"]]), nets[name], var[name], full=True)
            cov, half = flow_band(th[0], C[0], p_["tau_w"], p_["tau_y"], p_["K"], p_["n"], box, rng)
            ty, K, n = ph.physical_from_theta(th[0, 0], th[0, 1], th[0, 2], p_["tau_w"])
            from src.metrics import flow_curve_log_rms
            e = float(flow_curve_log_rms(ty, K, n, p_["tau_y"], p_["K"], p_["n"], p_["tau_w"])[0])
            out.append(dict(network=model, lab=p_["lab"], material_id=p_["material_id"].replace("GB_", ""),
                            profile_id=p_["profile_id"], err_fc=e, band_cov90=cov, band_halfwidth=half,
                            sig_beta=sig[0, 0], sig_n=sig[0, 1], sig_kappa=sig[0, 2]))
    r = pd.DataFrame(out)
    r.to_csv(OUT / "real_per_profile.csv", index=False)
    by = r.groupby(["network", "material_id"]).agg(err=("err_fc", "median"), cov90=("band_cov90", "median"),
                                                     halfwidth=("band_halfwidth", "median"), n=("err_fc", "size"))
    by.to_csv(OUT / "real_by_fluid.csv")
    pd.set_option("display.width", 200)
    print(by.round(3).to_string())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["train", "evaluate"])
    a = ap.parse_args(argv)
    if a.part == "train":
        for name in GEN:
            train_var(name)
    else:
        evaluate()


if __name__ == "__main__":
    main()
