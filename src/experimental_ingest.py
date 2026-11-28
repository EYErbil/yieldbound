"""Assemble the digitized Hadj Arab et al. (2024) profiles into a material-grouped table.

python -m src.experimental_ingest
Writes data/experimental/hadjarab2024_profiles.csv (long format, one row per digitized bin) and
data/experimental/hadjarab2024_profile_index.csv (one row per profile, with labels).

Digitization uncertainty per bin: u_unc = sqrt((spread/2)^2 + (half-pixel)^2), where spread is the range of
column-wise band centres inside the 0.1 mm bin and half-pixel = 0.5 px in velocity units.
"""
import json

import numpy as np
import pandas as pd

from src.config import ROOT

EXP = ROOT / "data" / "experimental"
FIG_FILES = {"F1": "hadjarab2024_fig5_F1_trace.json", "F2": "hadjarab2024_fig6_F2_trace.json",
             "F3": "hadjarab2024_fig7_F3_trace.json"}
HALF_PIXEL_U = {"F1": 0.5 * 0.06 / 667.5, "F2": 0.5 * 0.20 / 645.0, "F3": 0.5 * 0.035 / 583.0}  # per-figure calibration (axis span / pixel span)


def load(meta_path=EXP / "hadjarab2024_metadata.json", half_pixel=None):
    meta = json.loads(meta_path.read_text())
    R = meta["geometry"]["R_m"]
    L = meta["geometry"]["tap_spacing_m"]
    half_pixel = half_pixel or HALF_PIXEL_U
    rows, index = [], []
    for fid, fname in FIG_FILES.items():
        path = EXP / "raw_digitized" / fname
        if not path.exists():
            continue
        f = meta["fluids"][fid]
        tr = json.loads(path.read_text())
        ref = f["rheometer_vane_table1"]
        fits_key = [k for k in f if k.startswith("authors_profile_fits")][0]
        for color, dp in f["profiles"].items():
            bins = np.array(tr[color], dtype=float)
            r_mm = bins[:, 0]
            keep = (r_mm >= -R * 1e3 - 1e-9) & (r_mm <= 1e-9)  # physical half-profile only
            b = bins[keep]
            x = np.abs(b[:, 0]) / (R * 1e3)
            unc = np.sqrt((b[:, 2] / 2) ** 2 + half_pixel[fid] ** 2)
            pid = f"{fid}_dP{int(dp)}"
            G = dp / L
            for xi, ui, ei, nc in zip(x, b[:, 1], unc, b[:, 3]):
                rows.append(dict(material_id=fid, profile_id=pid, x=xi, r_m=xi * R, u_m_per_s=ui, u_unc_digitization=ei,
                                 n_columns=int(nc)))
            af = f[fits_key][str(int(dp))]
            index.append(dict(material_id=fid, profile_id=pid, source="HadjArab2024_digitized", figure=f["figure"],
                              color=color, dP_Pa=dp, G_Pa_per_m=G, R_m=R, tau_w=G * R / 2,
                              tau_y_ref=ref["tau_y"], K_ref=ref["K"], n_ref=ref["n"],
                              reference_label_type="rheometer_vane_independent",
                              tau_y_fitted_authors=af[0], K_fitted_authors=af[1], n_fitted_authors=af[2],
                              n_bins=int(keep.sum())))
    return pd.DataFrame(rows), pd.DataFrame(index)


def sample_at(prof, x_sensors):
    """Linear interpolation of a digitized (dense) profile at fixed sensor radii.

    The digitized profile has ~76 bins over 0 <= x <= 1, much denser than any sensor set used,
    so this is sub-sampling of measured data, not invention of new sensors.
    """
    p = prof.sort_values("x")
    return np.interp(x_sensors, p.x.values, p.u_m_per_s.values), np.interp(x_sensors, p.x.values, p.u_unc_digitization.values)


def main():
    df, idx = load()
    df.to_csv(EXP / "hadjarab2024_profiles.csv", index=False)
    idx.to_csv(EXP / "hadjarab2024_profile_index.csv", index=False)
    print(idx[["profile_id", "dP_Pa", "tau_w", "n_bins"]].to_string(index=False))
    print(df.groupby("profile_id").u_unc_digitization.median().describe())


if __name__ == "__main__":
    main()
