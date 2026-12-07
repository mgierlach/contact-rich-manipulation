"""Summarise the grip-channel DAgger runs: per-checkpoint outcomes, paired tests on the shared evaluation seeds, figure.

usage (from packages/touchpolicy): uv run --no-sync python scripts/analyse_dagger.py
Reads ../../runs/{act_*_s0,dagger_*}/eval_fragile_ens100.csv (gitignored) and writes the committed copies to
results/dagger/: evals/*.csv (one row per episode), summary.csv, paired.csv, dagger.png. With --from-results it
re-reads the committed copies instead, so the tables and figure rebuild without the run directories.
"""
from __future__ import annotations

import argparse
import math
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parents[1]
RUNS = HERE.parents[1] / "runs"
OUT = HERE / "results" / "dagger"
EVAL = "eval_fragile_ens100.csv"
STAGES = ["BC", "round 1", "round 2", "round 3"]
CKPTS = {"vision_touch": ["act_vision_touch_s0", "dagger_vt_it1", "dagger_vt_it2", "dagger_vt_it3"],
         "vision": ["act_vision_s0", "dagger_v_it1", "dagger_v_it2", "dagger_v_it3"]}
CONTROL = "dagger_vt_control"
LABEL = {"vision_touch": "vision + touch", "vision": "vision only"}
SERIES = {"vision_touch": "#257de0", "vision": "#f47230"}   # report palette, fixed order
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def load(name: str, src: Path) -> pd.DataFrame:
    return pd.read_csv(src / name / EVAL if src == RUNS else src / f"{name}.csv").set_index("seed")


def row(name: str, variant: str, stage: str, d: pd.DataFrame) -> dict:
    k, n = int((d.outcome == "success").sum()), len(d)
    lo, hi = wilson(k, n)
    held = d[d.outcome != "not_grasped"]
    return dict(ckpt=name, variant=variant, stage=stage, n=n, success=k / n, ci_lo=lo, ci_hi=hi,
                crushed=(d.outcome == "crushed").mean(), not_grasped=(d.outcome == "not_grasped").mean(),
                dropped=(d.outcome == "dropped").mean() if "dropped" in set(d.outcome) else 0.0,
                median_peak_grip_held=held.peak_grip.median(),
                median_peak_over_crush=(held.peak_grip / held.crush).median())


def paired(a: str, b: str, da: pd.DataFrame, db: pd.DataFrame) -> dict:
    sa = da.outcome == "success"
    sb = (db.outcome == "success").reindex(sa.index)
    wins, losses = int((sa & ~sb).sum()), int((~sa & sb).sum())
    p = binomtest(wins, wins + losses).pvalue if wins + losses else 1.0
    return dict(a=a, b=b, n=len(sa), a_only_success=wins, b_only_success=losses, mcnemar_exact_p=p)


def figure(s: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    x = range(len(STAGES))
    for ax, col, title in ((axes[0], "success", "Success"), (axes[1], "crushed", "Crushed")):
        ends = sorted(100 * s[(s.stage == "round 3")][col])
        merge = ends[-1] - ends[0] < 4                                   # labels would collide: one range label
        if merge:
            ax.annotate(f"{ends[0]:.0f}–{ends[-1]:.0f}%", (3, sum(ends) / 2), xytext=(8, 0),
                        textcoords="offset points", va="center", color=INK, fontsize=9)
        for v in CKPTS:
            g = s[(s.variant == v) & (s.stage != "control")].set_index("stage").loc[STAGES]
            ax.plot(x, 100 * g[col], marker="o", ms=6, lw=2, color=SERIES[v], label=LABEL[v],
                    markeredgecolor="white", markeredgewidth=1.5, zorder=3)
            if col == "success":
                ax.fill_between(x, 100 * g.ci_lo, 100 * g.ci_hi, color=SERIES[v], alpha=0.10, lw=0)
            if not merge:
                ax.annotate(f"{100 * g[col].iloc[-1]:.0f}%", (3, 100 * g[col].iloc[-1]), xytext=(8, 0),
                            textcoords="offset points", va="center", color=INK, fontsize=9)
        c = s[s.stage == "control"].iloc[0]
        ax.plot([1], [100 * c[col]], marker="D", ms=6, color="white", markeredgecolor=SERIES["vision_touch"],
                markeredgewidth=1.8, ls="none", label="control: same fine-tune, expert data only", zorder=4)
        ax.set_xticks(list(x), STAGES)
        ax.set_xlim(-0.3, 3.5)
        ax.set_ylim(0, 75)
        ax.set_ylabel("% of 100 held-out episodes", color=INK2)
        ax.set_title(title, loc="left", color=INK, fontsize=10)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.suptitle("Grip-channel DAgger: success and crushes per round (band: 95% Wilson CI)", x=0.01, ha="left",
                 color=INK, fontsize=10.5)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from-results", action="store_true", help="rebuild from results/dagger/evals")
    a = ap.parse_args()
    src = OUT / "evals" if a.from_results else RUNS
    (OUT / "evals").mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True})
    data, rows = {}, []
    for v, names in CKPTS.items():
        for name, stage in zip(names, STAGES, strict=True):
            data[name] = load(name, src)
            rows.append(row(name, v, stage, data[name]))
    data[CONTROL] = load(CONTROL, src)
    rows.append(row(CONTROL, "vision_touch", "control", data[CONTROL]))
    if not a.from_results:
        for name in data:
            shutil.copy(RUNS / name / EVAL, OUT / "evals" / f"{name}.csv")
    s = pd.DataFrame(rows)
    s.round(4).to_csv(OUT / "summary.csv", index=False)
    pairs = [(CKPTS[v][3], CKPTS[v][0]) for v in CKPTS] + [(CONTROL, CKPTS["vision_touch"][0]),
                                                           (CKPTS["vision_touch"][3], CKPTS["vision"][3])]
    p = pd.DataFrame([paired(x, y, data[x], data[y]) for x, y in pairs])
    p.round(4).to_csv(OUT / "paired.csv", index=False)
    figure(s, OUT / "dagger.png")
    with pd.option_context("display.width", 160):
        print(s.round(3).to_string(index=False))
        print(p.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
