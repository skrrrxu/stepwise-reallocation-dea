"""Outputs of Algorithm 1 as tables (CSV): one row per round, the allocations, and the data
and layers after every round."""
from __future__ import annotations
import json
from pathlib import Path as FsPath
import numpy as np
import pandas as pd
from .algorithm import Path
from .config import ROOT


def round_table(path: Path) -> pd.DataFrame:
    """One row per round with the outputs listed in Algorithm 1."""
    rows = []
    d0 = path.data[0]
    o = d0.idx(path.focal)
    nm = d0.variables()
    m, r, q = d0.m, d0.r, d0.q
    for t, rec in enumerate(path.rounds):
        ds, de = path.data[t], path.data[t + 1]
        tr, rr, ar = rec["target"], rec["receiving"], rec["adjusting"]
        gapv = np.concatenate([rec["C_o"], rec["R_o"], rec["D_o"]])
        others = np.arange(d0.n) != o
        ls, le = rec["layer_start"], rec["layer_end"]
        row = {"focal": path.focal, "round": t + 1, "layer_start": int(ls[o]), "layer_end": int(le[o]),
               "target": d0.names[tr.target], "candidates": len(tr.candidates), "components": tr.n_components,
               "variance_share": tr.share, "eta_bar": tr.eta_bar, "distance": float(tr.distances.min()),
               "dominated": tr.dominated, "tie": tr.tie, "theta_target": rec["theta_target"]}
        row.update({f"gap_{nm[v]}": gapv[v] for v in range(m + r + q)})
        for h, g in rec["gains"].items():
            row[f"group_before_{h}"] = g["before"]; row[f"group_after_{h}"] = g["after"]; row[f"group_gain_{h}"] = g["gain"]
        row.update(receiving_group=rec["receiving_group"], rule=rec["rule"], eps_star=rec["eps_star"],
                   eps_AT=rec["eps_AT"], eps=rec["eps"])
        row.update({f"w0_{nm[v]}": rec["w0"][v] for v in range(m + r + q)})
        row.update({f"wstar_{nm[v]}": rr.w[v] for v in range(m + r + q)})
        row.update(delta=rr.delta, xi=rr.xi, Pi=rr.Pi, selection_objective=rr.selection_objective)
        for st in rr.stages:
            key = st["stage"].lower().replace(" ", "")
            row[f"{key}_method"] = st["method"]; row[f"{key}_gap"] = st["gap"]; row[f"{key}_status"] = st["status"]
        row["max_gap"] = max(st["gap"] for st in rr.stages)
        row["violation"] = max(rr.stages[-1].get("violation", 0.0), ar.violation)
        slack = np.concatenate([rr.slack_phys["C"], rr.slack_phys["R"], rr.slack_phys["D"]])
        row.update({f"slack_{nm[v]}": slack[v] for v in range(m + r + q)})
        row.update({f"retirement_{nm[m + r + pp]}": rr.retirement[pp] for pp in range(q)})
        row["units_with_loss"] = int((rr.xi_units > 1e-9).sum())
        row.update(adjusting_objective=ar.objective, adjusting_status=ar.status, selection_status=ar.selection_status)
        row["others_layer_up"] = int(((le < ls) & others).sum()); row["others_layer_down"] = int(((le > ls) & others).sum())
        ts, te = ds.stacked().sum(0), de.stacked().sum(0)
        for v in range(m + r + q):
            row[f"total_{nm[v]}_start"] = ts[v]; row[f"total_{nm[v]}_end"] = te[v]
        row.update(surplus_change=rec["surplus_change"], seconds=rec["seconds"])
        rows.append(row)
    return pd.DataFrame(rows)


def allocation_table(path: Path) -> pd.DataFrame:
    """Long table: allocation of every unit and variable in every round."""
    d0 = path.data[0]
    nm = d0.variables()
    out = []
    for t, rec in enumerate(path.rounds):
        S, E = path.data[t].stacked(), path.data[t + 1].stacked()
        rr, ar = rec["receiving"], rec["adjusting"]
        alloc = np.zeros_like(S)
        alloc[rec["N"]] = np.hstack([rr.C, rr.R, rr.D])
        alloc[rec["Z"]] = np.hstack([ar.C, ar.R, ar.D])
        role = np.where(np.isin(np.arange(d0.n), rec["N"]), "receiving", "adjusting")
        for j in range(d0.n):
            for v in range(len(nm)):
                # for the focal unit, "end" also contains its move to the target (line 5)
                out.append({"focal": path.focal, "round": t + 1, "unit": d0.names[j], "role": role[j],
                            "is_focal": d0.names[j] == path.focal, "variable": nm[v], "start": S[j, v],
                            "allocation": alloc[j, v], "end": E[j, v],
                            "layer_start": int(rec["layer_start"][j]), "layer_end": int(rec["layer_end"][j]),
                            "theta0_before": rec["theta0_before"][j], "theta0_after": rec["theta0_after"][j]})
    return pd.DataFrame(out)


def state_table(path: Path) -> pd.DataFrame:
    """Data and layer of every unit at the start (round 0) and after every round."""
    out = []
    for t, (d, lay) in enumerate(zip(path.data, path.layers)):
        df = d.table(); df.insert(0, "round", t); df.insert(0, "focal", path.focal); df["layer"] = lay
        out.append(df)
    return pd.concat(out, ignore_index=True)


def summary(path: Path) -> dict:
    """The path of the focal unit in a few lines."""
    d0 = path.data[0]
    return {"focal": path.focal, "status": path.status, "rounds": len(path.rounds),
            "layers": "-".join(map(str, path.focal_layers)),
            "targets": "-".join(d0.names[r["target"].target] for r in path.rounds),
            "receiving_groups": "-".join(str(r["receiving_group"]) for r in path.rounds)}


def save_path(path: Path, folder: str | FsPath) -> None:
    folder = ROOT / folder
    folder.mkdir(parents=True, exist_ok=True)
    round_table(path).to_csv(folder / "rounds.csv", index=False)
    allocation_table(path).to_csv(folder / "allocations.csv", index=False)
    state_table(path).to_csv(folder / "states.csv", index=False)
    with open(folder / "summary.json", "w") as f:
        json.dump(summary(path), f, indent=2)
