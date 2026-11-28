"""Assemble the digitized Peixinho (2004) thesis profiles (second, independent laboratory).

python -m src.ingest_peixinho

Source: J. Peixinho, PhD thesis, Universite Henri Poincare - Nancy 1 (2004), HAL tel-01748373.
Figures 2.2 (one profile) and 2.3 (three profiles of a second Carbopol batch). Pixel traces and the
digitization method are in data/experimental/raw_digitized/peixinho2004_traces.json.

What the thesis gives per profile: normalized velocity u/U versus r/R (LDV), the bulk velocity U from an
electromagnetic flow meter, and rheometer Herschel-Bulkley parameters measured on the same batch
(cone-plate rheometer, AR-2000; a rheometer test is run before and after each experiment, thesis p. 36).
What it does NOT give: the pressure drop of each profile. So the wall stress is not measured here.

Wall stress used for scoring only ("rheometer-implied"): the tau_w at which the rheometer law carries the
measured bulk velocity U through the pipe (exact laminar HB flow rate). It is never an input to a method.

Caption consistency check (printed by main):
  Fig 2.2: the caption's (tau_0, K, n, U) reproduce its Hb (0.41 vs 0.42) and Re' (265 vs 280). Consistent.
  Fig 2.3: the caption's U values (0.16, 0.78, 1.32 m/s) are NOT consistent with its own Hb, Re' and the plug
  radius drawn in the figure. Multiplying U by 3.52 reproduces all three (Hb 1.33/0.50/0.36, Re' 73/857/1873,
  plug radius 0.314 R). We therefore use U_eff = 3.52 x caption U for Fig 2.3 and flag it.
  The factor comes only from the author's own numbers (Hb, Re', drawn plug), never from our velocity fits.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from src import physics as ph
from src.config import ROOT

EXP = ROOT / "data" / "experimental"
R_PIPE = 0.015  # m (thesis p. 23: R = 15 mm)
RHO = 1000.0
U_FACTOR_FIG23 = 3.52  # see module docstring; derived from the plug radius drawn by the author (0.314 R)

PROFILES = {
    # profile key: (material, figure, marker, tau_0, K, n, U_caption, Hb_caption, Re_caption, axis offset)
    "fig2_2": ("P1", "2.2", "filled triangle", 46.0, 15.0, 0.38, 3.0, 0.42, 280, None),
    "fig2_3a": ("P2", "2.3", "open square", 11.0, 0.87, 0.62, 0.16, 1.33, 70, 1.0),
    "fig2_3b": ("P2", "2.3", "open circle", 11.0, 0.87, 0.62, 0.78, 0.51, 750, 0.5),
    "fig2_3c": ("P2", "2.3", "plus", 11.0, 0.87, 0.62, 1.32, 0.36, 1700, 0.0),
}
UNC_PX = {"auto": 1.0, "auto_relaxed": 1.0, "auto_wall": 1.5, "manual_cluster": 2.0}  # marker-centre uncertainty


def tau_w_from_U(tau_y, K, n, U, R=R_PIPE):
    return brentq(lambda tw: ph.hb_bulk_velocity(tau_y, K, n, R, 2 * tw / R) - U, tau_y * (1 + 1e-9), 1e7)


def _pixels_to_data(tr, key):
    pts = tr[key]["points_px"]
    if key == "fig2_2":
        c = tr["calibration"]["fig2_2"]
        xc, xs = (c["x_minus1_px"] + c["x_plus1_px"]) / 2, (c["x_plus1_px"] - c["x_minus1_px"]) / 2
        x = np.array([(p[0] - xc) / xs for p in pts])
        u = np.array([(c["y_u0_px"] - p[1]) / c["px_per_unit_u_over_U"] for p in pts])
        upx = 1 / c["px_per_unit_u_over_U"]
    else:
        c = tr["calibration"]["fig2_3"]
        xc, xs = (c["x_minus1_px"] + c["x_plus1_px"]) / 2, (c["x_plus1_px"] - c["x_minus1_px"]) / 2
        off = PROFILES[key][9]
        x = np.array([(p[0] - xc) / xs for p in pts])
        u = np.array([c["y_ref_value"] - (p[1] - c["y_ref_px"]) / c["px_per_unit"] + off for p in pts])
        upx = 1 / c["px_per_unit"]
    flag = [p[2] for p in pts]
    unc = np.array([UNC_PX[f] * upx for f in flag])
    return x, u, unc, flag


def symmetry_offset(x, u):
    """Centre offset d (in R) that best overlays the left half on the right half (Fig 2.2 only)."""
    def mismatch(d):
        L = np.c_[-(x[x < d] - d), u[x < d]]
        Rr = np.c_[x[x > d] - d, u[x > d]]
        L, Rr = L[np.argsort(L[:, 0])], Rr[np.argsort(Rr[:, 0])]
        lo, hi = max(L[0, 0], Rr[0, 0]), min(L[-1, 0], Rr[-1, 0])
        q = Rr[(Rr[:, 0] >= lo) & (Rr[:, 0] <= hi)]
        return np.sqrt(np.mean((np.interp(q[:, 0], L[:, 0], L[:, 1]) - q[:, 1]) ** 2))
    ds = np.linspace(-0.03, 0.03, 121)
    m = [mismatch(d) for d in ds]
    return ds[int(np.argmin(m))], min(m), mismatch(0.0)


def load():
    tr = json.loads((EXP / "raw_digitized" / "peixinho2004_traces.json").read_text())
    rows, index, checks = [], [], []
    for key, (mat, fig, marker, ty, K, n, Uc, Hb_c, Re_c, _) in PROFILES.items():
        x, u, unc, flag = _pixels_to_data(tr, key)
        if key == "fig2_2":
            d, mis, mis0 = symmetry_offset(x, u)
            checks.append(f"Fig 2.2 symmetry: best centre offset {d:+.4f} R (rms mismatch {mis:.4f} U; {mis0:.4f} U at 0)")
            x = x - d
        U = Uc * (U_FACTOR_FIG23 if fig == "2.3" else 1.0)
        tw = tau_w_from_U(ty, K, n, U)
        Hb = ty / (K * (U / R_PIPE) ** n)
        Re = ph.reynolds_metzner_reed(U, tw, RHO)
        checks.append(f"{key}: U={U:.3f} m/s, rheometer-implied tau_w={tw:.1f} Pa, beta={ty / tw:.3f}, "
                      f"Hb={Hb:.2f} (caption {Hb_c}), Re'={Re:.0f} (caption {Re_c})")
        pid = f"{mat}_{key}"
        xs = np.abs(x)
        for xi, ui, ei, fl, side in zip(xs, u, unc, flag, np.sign(x)):
            rows.append(dict(material_id=mat, profile_id=pid, x=xi, side=int(side), u_over_U=ui, u_m_per_s=ui * U,
                             u_unc_digitization=ei * U, flag=fl))
        o = np.argsort(xs)
        flux = 2 * np.trapezoid(np.r_[xs[o], 1.0] * np.r_[u[o], 0.0], np.r_[xs[o], 1.0])
        index.append(dict(material_id=mat, profile_id=pid, source="Peixinho2004_thesis_digitized", figure=fig,
                          marker=marker, R_m=R_PIPE, U_caption=Uc, U_used=U,
                          U_note="caption" if fig == "2.2" else f"caption x {U_FACTOR_FIG23} (caption-consistency)",
                          G_Pa_per_m=np.nan, tau_w=tw, tau_w_source="rheometer-implied from U (scoring only)",
                          tau_y_ref=ty, K_ref=K, n_ref=n, reference_label_type="rheometer_coneplate_independent",
                          Hb_caption=Hb_c, Re_caption=Re_c, Hb_check=Hb, Re_check=Re, x_last=xs.max(),
                          flux_check=flux, n_points=len(xs)))
    return pd.DataFrame(rows), pd.DataFrame(index), checks


def dense_half_profile(prof):
    """Single-valued half profile: points sorted by x (both halves of Fig 2.2 merged)."""
    p = prof.sort_values("x")
    return p.x.values, p.u_m_per_s.values


def sample_with_wall(prof, x_sensors):
    """Interpolate at sensor radii. Sensors beyond the last digitized point (only the wall sensor x = 1)
    get a linear extrapolation from the outermost points, clipped at 0. Flagged as extrapolated."""
    x, u = dense_half_profile(prof)
    out = np.interp(x_sensors, x, u)
    beyond = x_sensors > x.max()
    if beyond.any():
        k = np.argsort(x)[-4:]  # outermost four points, least-squares line
        a, b = np.polyfit(x[k], u[k], 1)
        out[beyond] = np.maximum(a * x_sensors[beyond] + b, 0.0)
    return out, beyond


def main():
    df, idx, checks = load()
    df.to_csv(EXP / "peixinho2004_profiles.csv", index=False)
    idx.to_csv(EXP / "peixinho2004_profile_index.csv", index=False)
    print("\n".join(checks))
    print(idx[["profile_id", "U_used", "tau_w", "x_last", "flux_check", "n_points"]].round(3).to_string(index=False))
    for pid, g in df.groupby("profile_id"):
        u1, ext = sample_with_wall(g, np.array([1.0]))
        print(f"{pid}: extrapolated wall value u(R)/U = {u1[0] / idx.set_index('profile_id').U_used[pid]:.3f}")


if __name__ == "__main__":
    main()
