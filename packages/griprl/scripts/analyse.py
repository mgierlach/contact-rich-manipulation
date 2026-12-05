"""Summarise the RL matrix: learning curves, final table with Wilson CIs, reward-hacking check.

usage: python scripts/analyse.py --runs runs --out results
"""
import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tacsim.evaluate import wilson

LABEL = {0: "proprio only", 1: "+ tactile"}
COLOR = {0: "#9c9c9c", 1: "#257de0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)
    curves, finals = [], []
    for d in sorted(Path(a.runs).glob("*_t*_*_s*")):
        if not (d / "final_eval.csv").exists():
            continue
        args = json.loads((d / "args.json").read_text())
        c = pd.read_csv(d / "curve.csv").assign(**{k: args[k] for k in ("algo", "tactile", "reward", "seed")})
        f = pd.read_csv(d / "final_eval.csv").assign(**{k: args[k] for k in ("algo", "tactile", "reward", "seed")})
        curves.append(c); finals.append(f)
    C, F = pd.concat(curves), pd.concat(finals)

    rows = []
    for key, g in F.groupby(["algo", "reward", "tactile"]):
        n = len(g); k = int((g.outcome == "success").sum())
        per_seed = g.groupby("seed").outcome.apply(lambda s: (s == "success").mean())
        lo, hi = wilson(k, n)
        rows.append(dict(algo=key[0], reward=key[1], obs=LABEL[key[2]], seeds=len(per_seed), episodes=n,
                         success=k / n, success_lo=lo, success_hi=hi, seed_min=per_seed.min(), seed_max=per_seed.max(),
                         crushed=(g.outcome == "crushed").mean(), dropped=(g.outcome == "dropped").mean(),
                         avoided=g.outcome.isin(["not_grasped", "timeout"]).mean(),
                         mean_force_factor=g.mean_force_factor.mean()))
    T = pd.DataFrame(rows)
    T.to_csv(out / "rl_final.csv", index=False)
    pd.set_option("display.width", 220)
    print(T.round(3).to_string(index=False))
    cat = F.groupby(["algo", "reward", "tactile", "category"]).outcome.apply(lambda s: (s == "success").mean()).unstack()
    print(cat.round(2).to_string())
    print("\nforce factor by category (tactile=1):")
    print(F[F.tactile == 1].groupby(["algo", "reward", "category"]).mean_force_factor.mean().unstack().round(2).to_string())

    combos = [(al, rw) for al in ("ppo", "sac") for rw in ("sparse", "dense")
              if ((C.algo == al) & (C.reward == rw)).any()]
    fig, axes = plt.subplots(1, len(combos), figsize=(3 * len(combos) + 0.5, 3.2), dpi=150, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (al, rw) in zip(axes, combos):
        for t in (0, 1):
            g = C[(C.algo == al) & (C.reward == rw) & (C.tactile == t)]
            if g.empty:
                continue
            s = g.groupby("steps").success.agg(["mean", "min", "max"])
            ax.fill_between(s.index, s["min"], s["max"], color=COLOR[t], alpha=0.18, lw=0)
            ax.plot(s.index, s["mean"], color=COLOR[t], lw=2, label=LABEL[t])
        ax.set_title(f"{al.upper()}, {rw} reward", loc="left", fontsize=9, color="#191919")
        ax.set_xlabel("environment steps", fontsize=8, color="#666666"); ax.tick_params(labelsize=7, length=0)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color("#9c9c9c"); ax.spines["bottom"].set_color("#9c9c9c")
    axes[0].set_ylabel("success on held-out instances", fontsize=8, color="#666666")
    axes[0].legend(frameon=False, fontsize=7.5, loc="lower right")
    fig.suptitle("Learning the grip force with RL\n(fragile split; mean and range over 3 seeds)", x=0.01, ha="left",
                 fontsize=10, color="#191919")
    fig.tight_layout(rect=(0, 0, 1, 0.86)); fig.savefig(out / "rl_curves.png")


if __name__ == "__main__":
    main()
