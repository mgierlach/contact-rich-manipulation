"""Grasp-snapshot features from tacsim LeRobot datasets (parquet only, no video).

Per episode, two moments:
  close: last frame of the "close" phase. The object is squeezed but still resting on the table.
  lift:  the first LIFT_K frames of the "lift" phase, when the pads start carrying the object's weight.

Train on datasets where the grip command does NOT depend on the hidden instance (vision_only,
tactile_reactive). In the privileged dataset the force level itself encodes the answer (leakage).
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

PHASES = ["hover", "descend", "close", "lift", "carry", "lower", "release", "retreat", "settle", "home"]
CLOSE, LIFT = PHASES.index("close"), PHASES.index("lift")
LIFT_K = 10
CATS = ["egg_carton", "crisps_bag", "fruit", "bottle", "box"]


def load_frames(root: str | Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(Path(root) / "data" / "**" / "*.parquet"), recursive=True))
    cols = ["episode_index", "frame_index", "observation.state", "observation.tactile", "phase"]
    return pd.concat([pd.read_parquet(f, columns=cols) for f in files], ignore_index=True)


def _tac(x) -> np.ndarray:
    return np.asarray(x, dtype=np.float32).reshape(2, 3, 4, 3)     # pad, channel(normal, s_across, s_along), along, across


def snapshot(tac: np.ndarray, state: np.ndarray, prefix: str) -> dict:
    n = tac[:, 0]
    f = {f"{prefix}_normal_{p}": float(n[p].sum()) for p in range(2)}
    for p in range(2):
        f[f"{prefix}_shear_across_{p}"] = float(tac[p, 1].sum())
        f[f"{prefix}_shear_along_{p}"] = float(tac[p, 2].sum())
        f[f"{prefix}_ntaxels_{p}"] = float((n[p] > 0.02).sum())
        rows = n[p].sum(axis=1)
        f[f"{prefix}_centroid_along_{p}"] = float((rows * np.arange(4)).sum() / max(rows.sum(), 1e-6))
    f[f"{prefix}_jaw"] = float(state[5])
    f[f"{prefix}_torque"] = float(state[6])
    return f


def episode_features(frames: pd.DataFrame) -> pd.DataFrame:
    out = []
    for ep, g in frames.groupby("episode_index", sort=True):
        g = g.sort_values("frame_index")
        ph = np.stack(g["phase"].to_numpy())[:, 0]
        row = {"episode_index": int(ep)}
        ci = np.flatnonzero(ph == CLOSE)
        li = np.flatnonzero(ph == LIFT)[:LIFT_K]
        if len(ci) == 0 or len(li) < 3:
            continue
        st = np.stack(g["observation.state"].to_numpy())
        tc = g["observation.tactile"].to_numpy()
        row.update(snapshot(_tac(tc[ci[-1]]), st[ci[-1]], "close"))
        lift = [snapshot(_tac(tc[i]), st[i], "lift") for i in li]
        for k in lift[0]:
            v = np.array([d[k] for d in lift])
            row[f"{k}_mean"], row[f"{k}_last"] = float(v.mean()), float(v[-1])
        # load sensing: change in along-shear between end of close and lift (removes internal squeeze shear)
        for p in range(2):
            row[f"dshear_along_{p}"] = row[f"lift_shear_along_{p}_last"] - row[f"close_shear_along_{p}"]
        row["dshear_along_sum"] = row["dshear_along_0"] + row["dshear_along_1"]
        tot_n = row["lift_normal_0_last"] + row["lift_normal_1_last"]
        row["friction_use"] = abs(row["dshear_along_sum"]) / max(tot_n, 1e-6)
        out.append(row)
    return pd.DataFrame(out)


def dataset_table(root: str | Path) -> pd.DataFrame:
    """One row per episode: features + hidden targets + outcome."""
    meta = pd.read_parquet(Path(root) / "meta" / "tacsim_episodes.parquet")
    feats = episode_features(load_frames(root))
    d = feats.merge(meta, on="episode_index")
    d["log_mass"], d["log_crush"], d["log_fmin"] = np.log(d.inst_mass), np.log(d.inst_crush), np.log(d.inst_f_min)
    return d
