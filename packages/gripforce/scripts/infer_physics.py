"""How much hidden physics does touch reveal, and when?

R^2 (5-fold CV) of predicting each hidden quantity from:
  category only  (= what vision can know; the category is visible)
  + touch at end of close (object squeezed, still on the table)
  + touch during lift (pads now carry the weight)
usage: python scripts/infer_physics.py --data ../../data/tacsim-fragile-visiononly --out results/infer_physics
"""
import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from gripforce.features import dataset_table
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGETS = {"log_mass": "mass", "inst_mu": "friction μ", "log_fmin": "min. hold force", "log_crush": "crush force",
           "grip_gain": "gripper gain"}


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results/infer_physics")
    a = ap.parse_args()
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    d = dataset_table(a.data)
    d = d[d.outcome.isin(["success", "dropped", "crushed", "timeout"])].reset_index(drop=True)
    cat = pd.get_dummies(d.inst_category, prefix="cat").astype(float)
    close = [c for c in d.columns if c.startswith("close_")]
    lift = [c for c in d.columns if c.startswith(("lift_", "dshear")) or c == "friction_use"]
    sets = {"category only (vision)": [], "+ touch at close": close, "+ touch during lift": close + lift}
    kf = KFold(5, shuffle=True, random_state=0)
    rows = []
    for tgt in TARGETS:
        y = d[tgt].to_numpy()
        for name, cols in sets.items():
            X = pd.concat([cat, d[cols]], axis=1).to_numpy()
            for mname, model in {"ridge": make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13))),
                                 "gbm": HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0)}.items():
                if not cols and mname == "gbm":
                    continue
                p = cross_val_predict(model, X, y, cv=kf)
                rows.append(dict(target=tgt, features=name, model=mname, r2=r2(y, p), n=len(y)))
    R = pd.DataFrame(rows)
    best = R.sort_values("r2").groupby(["target", "features"], sort=False).tail(1)
    best = best.pivot(index="target", columns="features", values="r2")[list(sets)].loc[list(TARGETS)]
    R.to_csv(f"{out}.csv", index=False)
    print(f"n episodes = {len(d)}  ({d.inst_category.value_counts().to_dict()})")
    print(best.round(3).to_string())
    (out.parent / f"{out.name}_meta.json").write_text(json.dumps(dict(data=a.data, n=len(d))))

    fig, ax = plt.subplots(figsize=(8.2, 3.6), dpi=150)
    colors = ["#9c9c9c", "#89b8ed", "#257de0"]
    x = np.arange(len(TARGETS)); w = 0.26
    for k, (name, col) in enumerate(zip(sets, colors)):
        v = best[name].clip(lower=0).to_numpy()
        bars = ax.bar(x + (k - 1) * (w + 0.02), v, w, color=col, label=name)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val + 0.015, f"{val:.2f}", ha="center", fontsize=7, color="#191919")
    ax.set_xticks(x, [TARGETS[t] for t in TARGETS], fontsize=8.5)
    ax.set_ylim(0, 1.08); ax.set_ylabel("R² (5-fold CV)", fontsize=8.5, color="#666666")
    ax.set_title("What touch reveals about a hidden object instance, and when", loc="left", fontsize=10, color="#191919")
    ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper left")
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color("#9c9c9c"); ax.spines["bottom"].set_color("#9c9c9c"); ax.tick_params(length=0, labelsize=8)
    fig.tight_layout(); fig.savefig(f"{out}.png")


if __name__ == "__main__":
    main()
