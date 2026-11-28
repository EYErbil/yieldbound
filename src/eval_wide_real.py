"""Networks trained on the original prior vs on the wide prior, on all experimental profiles (post hoc).

python -m src.eval_wide_real      (after python -m src.generalization wide and python -m src.ingest_garciablanco)

Same inputs as the main evaluation (m = 8, sensors from the axis to the wall); error per trained copy, then the mean
over the three copies, as in the paper. No-slip networks are also given the inputs with the wall velocity subtracted.
Outputs results/generalization/wide_real_per_profile.csv and wide_real_by_fluid.csv
"""
import json

import numpy as np
import pandas as pd

from src import physics as ph
from src.config import ROOT
from src.consistency_check import X8, real_inputs
from src.metrics import flow_curve_log_rms
from src.mlp import features
from src.probe_slip import load_checkpoint

OUT = ROOT / "results" / "generalization"


def nets_for(model):
    name = f"conf_{model}"
    lam = json.loads((ROOT / "results" / name / "compute_cost.json").read_text())["lambda_star"]
    out = {f"{model} network, original prior": [load_checkpoint(ROOT / "checkpoints" / name /
                                                                   f"mlp_lam{lam:g}_seed{s}.npz")[:2] for s in (0, 1, 2)]}
    for ck in sorted((ROOT / "checkpoints").glob(f"gen_wide_{model}_N*")):
        N = int(ck.name.split("_N")[-1])
        out[f"{model} network, wide prior, N = {N}"] = [load_checkpoint(ck / f"mlp_seed{s}.npz")[:2] for s in (0, 1, 2)]
    return out


def main():
    rows = []
    nets = {**nets_for("noslip"), **nets_for("slip")}
    for p in real_inputs():
        variants = {"raw": p["u"], "wall velocity subtracted": p["u"] - p["u"][-1]}
        for name, nn in nets.items():
            for vname, u in variants.items():
                if vname != "raw" and not name.startswith("noslip"):
                    continue
                X, _, _ = features(X8, u[None, :], np.array([p["R"]]))
                th = np.mean([net.forward(std(X))[0][0] for net, std in nn], axis=0)   # three copies averaged
                ty, K, n = ph.physical_from_theta(th[0], th[1], th[2], p["tau_w"])
                rows.append(dict(lab=p["lab"], material_id=p["material_id"].replace("GB_", ""), profile_id=p["profile_id"],
                                 network=name, inputs=vname,
                                 err=float(flow_curve_log_rms(ty, K, n, p["tau_y"], p["K"], p["n"], p["tau_w"])[0])))
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "wide_real_per_profile.csv", index=False)
    by = df.groupby(["network", "inputs", "lab", "material_id"], as_index=False).err.median()
    by.to_csv(OUT / "wide_real_by_fluid.csv", index=False)
    pd.set_option("display.width", 220)
    print(by.pivot_table(index=["network", "inputs"], columns="material_id", values="err").round(3).to_string())


if __name__ == "__main__":
    main()
