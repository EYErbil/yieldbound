"""Data set C (third laboratory): Garcia-Blanco et al. (2023), Rheologica Acta 62:93-110, Fig. 7(a)-(c).

python -m src.ingest_garciablanco

PIV in a 25.9 mm pipe, three Carbopol gels (C1 0.08, C2 0.12, C3 0.16 wt%), 14 full profiles at measured pressure drops
over L = 1 m. Rules: tau_w = dP D / (4 L); reference = rheometer Herschel-Bulkley parameters measured with
cross-hatched parallel plates (CHPP, the slip-free geometry, Table 2 of the paper); the authors' PIV-derived parameters
(Table 3) come from the same velocity data and are stored for information only. Each half profile is kept separately;
sensor values are the average of the two halves, each interpolated, with the wall value a linear extrapolation of its
four outermost points (clipped at 0).

Outputs data/experimental/garciablanco2023_profiles.csv and garciablanco2023_profile_index.csv.
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT

EXP = ROOT / "data" / "experimental"
RAW = EXP / "raw_digitized" / "garciablanco2023_fig7_vector.json"
D, L = 0.0259, 1.0
R = D / 2
RHO = 997.5  # kg/m^3, Table 2 (997.3-997.8)
CHPP = {"C1": (0.262, 0.251, 0.634), "C2": (2.821, 0.85, 0.551), "C3": (6.994, 1.975, 0.495)}   # Table 2, CHPP
PIV_FIT = {"C1": (0.0, 0.394, 0.543), "C2": (1.05, 1.193, 0.481), "C3": (1.506, 3.452, 0.386)}  # Table 3 (not used)


def half(prof, side):
    h = prof[prof.side == side].sort_values("x")
    return h.x.values, h.u_m_per_s.values


def sample_sym(prof, x_sensors):
    """Average of the two halves at the sensor radii; per half, linear extrapolation of the 4 outermost points beyond
    the last measured radius (clipped at 0). Returns (u, extrapolated flags, half-difference)."""
    vals, beyond = [], np.zeros(len(x_sensors), bool)
    for side in (-1, 1):
        x, u = half(prof, side)
        v = np.interp(x_sensors, x, u)
        b = x_sensors > x.max()
        if b.any():
            a, c = np.polyfit(x[-4:], u[-4:], 1)
            v[b] = np.maximum(a * x_sensors[b] + c, 0.0)
        beyond |= b
        vals.append(v)
    vals = np.array(vals)
    return vals.mean(0), beyond, 0.5 * np.abs(vals[0] - vals[1])


def load():
    raw = json.loads(RAW.read_text())
    rows, idx = [], []
    for p in raw["profiles"]:
        fl, dp = p["fluid"], p["driven_pressure_Pa"]
        pid = f"{fl}_dP{dp}"
        for r_over_R, u, e in p["points"]:
            ok_err = e is not None and e < 0.03  # caps of neighbouring markers give spurious values above 3 cm/s
            rows.append(dict(material_id=f"GB_{fl}", profile_id=pid, x=abs(r_over_R), side=int(np.sign(r_over_R)),
                             u_m_per_s=u, u_err_piv=e if ok_err else np.nan))
        tw = dp * D / (4 * L)
        ty, K, n = CHPP[fl]
        G = ph.pressure_gradient_from_wall_stress(tw, R)
        idx.append(dict(material_id=f"GB_{fl}", profile_id=pid, source="GarciaBlanco2023_RheolActa_digitized",
                        figure=f"7({'abc'[int(fl[1]) - 1]})", marker_rgb=p["marker_rgb"], R_m=R, dP_Pa=dp, L_m=L,
                        tau_w=tw, G_Pa_per_m=G, tau_y_ref=ty, K_ref=K, n_ref=n,
                        reference_label_type="rheometer_CHPP_independent",
                        tau_y_pivfit=PIV_FIT[fl][0], K_pivfit=PIV_FIT[fl][1], n_pivfit=PIV_FIT[fl][2]))
    return pd.DataFrame(rows), pd.DataFrame(idx)


def checks(df, idx):
    """Symmetry, wall velocity, laminar check, and whether the reference reproduces the measured profile."""
    out = []
    xg = np.linspace(0.0, 1.0, 201)
    for _, p in idx.iterrows():
        d = df[df.profile_id == p.profile_id]
        u8, _, half_diff = sample_sym(d, np.arange(8) / 7)
        ug, _, hd = sample_sym(d, xg)
        ty, K, n = p.tau_y_ref, p.K_ref, p.n_ref
        beta = ty / p.tau_w
        u_ref = ph.hb_velocity(xg * R, ty, K, n, R, p.G_Pa_per_m)
        U_meas = 2 * np.trapezoid(ug * xg, xg)
        u_wall = u8[-1]
        # velocity increase across the yielded region: measured (wall velocity removed) vs rheometer prediction
        rise_ratio = (ug[0] - u_wall) / u_ref[0]
        re = float(ph.reynolds_metzner_reed(U_meas, p.tau_w, RHO))
        u91, _, _ = sample_sym(d, np.array([0.91]))
        out.append(dict(profile_id=p.profile_id, beta_ref=beta, u_center=ug[0], u_wall=u_wall,
                        u_091R_over_center=float(u91[0] / ug[0]),
                        # uniform slip velocity / centreline velocity needed to close the gap to the reference profile
                        slip_needed_over_center=float(1.0 - u_ref[0] / ug[0]),
                        wall_over_center=u_wall / ug[0], asym_max_over_center=float(hd.max() / ug[0]),
                        U_bulk_measured=U_meas, Re_MR=re, centre_ratio_meas_over_ref=ug[0] / u_ref[0],
                        rise_ratio_meas_over_ref=rise_ratio,
                        n_points=len(d), x_last=float(d.groupby("side").x.max().min())))
    return pd.DataFrame(out)


def main():
    df, idx = load()
    chk = checks(df, idx)
    idx = idx.merge(chk, on="profile_id")
    df.to_csv(EXP / "garciablanco2023_profiles.csv", index=False)
    idx.to_csv(EXP / "garciablanco2023_profile_index.csv", index=False)
    pd.set_option("display.width", 220)
    print(chk.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
