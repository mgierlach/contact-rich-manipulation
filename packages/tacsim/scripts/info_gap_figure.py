"""Information-gap figure: per-instance safe grip-force windows vs the single category-average force."""
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
from tacsim.expert import FORCE_Q
from tacsim.objects import category_mean, sample_instance

SPLIT, N, OVERSHOOT = "fragile", 40, 1.3
cats = ["egg_carton", "crisps_bag", "fruit"]
fig, axes = plt.subplots(1, 3, figsize=(10, 4.2), dpi=150, sharey=False)
rows = []
for ax, cat in zip(axes, cats):
    rng = np.random.default_rng(0)
    inst = [sample_instance(cat, rng, SPLIT) for _ in range(2000)]
    # physical window: holds with no safety margin (measured grasp efficiency included) and stays below crush
    # allowing for the ~1.3x peak-over-target overshoot measured in the simulator
    lo = np.array([i.f_min(safety=1.0) for i in inst]); hi = np.array([i.crush / OVERSHOOT for i in inst])
    m = category_mean(cat, SPLIT)
    tlo, thi = m.f_min(), 0.7 * m.crush
    target = float(np.exp(np.log(tlo) + FORCE_Q * (np.log(thi) - np.log(tlo))))
    miss = (target < lo) | (target > hi)
    infeasible = lo >= hi
    rows.append((cat, miss.mean(), infeasible.mean()))
    idx = np.argsort((lo[:N] + hi[:N]) / 2)
    for y, k in enumerate(idx):
        ok = lo[k] <= target <= hi[k]
        if lo[k] < hi[k]:
            ax.plot([lo[k], hi[k]], [y, y], color="#257de0" if ok else "#f47230", lw=3, solid_capstyle="round")
        else:
            ax.plot([hi[k]], [y], marker="x", color="#9c9c9c", ms=5)
    ax.axvline(target, color="#191919", lw=1.2)
    ax.text(target, N + 0.5, " category-average\n force", fontsize=7.5, color="#191919", va="bottom")
    ax.set_title(f"{cat.replace('_', ' ')}\nwindow misses the average: {miss.mean():.0%}", fontsize=9.5, color="#191919", loc="left")
    ax.set_yticks([]); ax.set_xlabel("grip force (N)", fontsize=8.5, color="#666666")
    ax.set_xscale("log"); ax.tick_params(labelsize=7.5, colors="#666666", length=0)
    ax.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4, 8, 16]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_ylim(-1, N + 6)
    ax.set_xlim(min(lo[:N].min(), hi[:N].min()) * 0.8, max(hi[:N].max(), target) * 1.25)
    for sp in ["top", "right", "left"]:
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#9c9c9c")
fig.suptitle("Each bar is one object instance: the grip force that holds it without crushing it (fragile split)",
             fontsize=10.5, color="#191919", x=0.01, ha="left")
fig.text(0.01, 0.01, "blue = the category-average force works   orange = it drops or crushes this instance   x = no safe force exists",
         fontsize=8, color="#666666")
fig.tight_layout(rect=(0, 0.04, 1, 0.95))
fig.savefig("results/info_gap_fragile.png")
for r in rows:
    print(f"{r[0]:11s} category-average force fails on {r[1]:.0%} of instances; infeasible {r[2]:.0%}")
