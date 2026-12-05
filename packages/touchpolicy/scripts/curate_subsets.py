"""A7: label-free curation of a mixed-quality demo set -> training subsets for ACT.

Scores use only what a real logger has: commanded actions and pad-force sensors (no outcome, no phase labels).
  jitter      p95 |2nd difference| of the arm joint commands (shaky teleoperation); flag > median + 3 MAD
  no_grasp    pad force never exceeds 0.3 N while the gripper is commanded closed
  grip_loss   while commanded closed, force collapses below 20% of its running peak and never recovers to 50%
  overforce   peak pad force / median peak of the same item category (crush risk)
  short       episode much shorter than its category median (early termination = crush/drop)
Filtered = drop episodes flagged by any rule. Arms written as JSON episode lists:
  all, filtered, random (same size as filtered), oracle (recorded success only; an upper bound, uses labels).

usage: python scripts/curate_subsets.py --data ../../data/tacsim-fragile-noisy --out ../../runs/a7
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd


def episode_scores(root: Path) -> pd.DataFrame:
    files = sorted(glob.glob(str(root / "data" / "chunk-*" / "*.parquet")))
    d = pd.concat([pd.read_parquet(f, columns=["episode_index", "action", "observation.grip_force"]) for f in files])
    meta = pd.read_parquet(root / "meta" / "tacsim_episodes.parquet")
    rows = []
    for e, g in d.groupby("episode_index"):
        a = np.stack(g["action"].to_numpy())
        f = np.stack(g["observation.grip_force"].to_numpy()).max(1)
        closed = a[:, 6] < 0.5                  # gripper channel: 1.0 = open, small value = closing-torque command
        jit = float(np.quantile(np.abs(np.diff(a[:, :5], 2, axis=0)).max(1), 0.95)) if len(a) > 3 else 0.0
        fc = f[closed]
        loss = False
        if len(fc) and fc.max() > 0.5:
            ref = np.maximum.accumulate(fc)
            for i in range(len(fc)):
                if ref[i] > 0.5 and fc[i] < 0.2 * ref[i] and fc[i:].max() < 0.5 * ref[i]:
                    loss = True
                    break
        rows.append(dict(episode_index=int(e), frames=len(a), jitter=jit, peak_force=float(f.max()),
                         no_grasp=bool(not len(fc) or fc.max() < 0.3), grip_loss=loss))
    s = pd.DataFrame(rows).merge(meta[["episode_index", "inst_category", "outcome", "expert_noise"]], on="episode_index")
    s["overforce"] = s.peak_force / s.groupby("inst_category").peak_force.transform("median")
    s["rel_len"] = s.frames / s.groupby("inst_category").frames.transform("median")
    return s


def flag(s: pd.DataFrame, jitter_k: float = 3.0, over: float = 1.6, short: float = 0.8) -> pd.DataFrame:
    s = s.copy()
    med = s.jitter.median()
    mad = (s.jitter - med).abs().median()
    s["f_jitter"] = s.jitter > med + jitter_k * 1.4826 * mad     # robust outlier rule, not a fixed fraction
    s["f_no_grasp"] = s.no_grasp
    s["f_grip_loss"] = s.grip_loss
    s["f_overforce"] = s.overforce > over
    s["f_short"] = s.rel_len < short
    s["flagged"] = s[[c for c in s if c.startswith("f_")]].any(axis=1)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    s = flag(episode_scores(Path(a.data)))
    s.to_csv(out / "scores.csv", index=False)
    fail = s.outcome != "success"
    report = {"n": len(s), "success_rate_all": round(float((~fail).mean()), 3)}
    for c in [c for c in s if c.startswith("f_")] + ["flagged"]:
        report[c] = dict(n=int(s[c].sum()), precision=round(float(fail[s[c]].mean()), 3) if s[c].any() else None,
                         recall=round(float(s[c][fail].mean()), 3))
    keep = s[~s.flagged].episode_index.tolist()
    rng = np.random.default_rng(a.seed)
    arms = {"all": s.episode_index.tolist(), "filtered": keep,
            "random": sorted(rng.choice(s.episode_index, size=len(keep), replace=False).tolist()),
            "oracle": s[~fail].episode_index.tolist()}
    for k, v in arms.items():
        (out / f"episodes_{k}.json").write_text(json.dumps([int(x) for x in v]))
        sub = s[s.episode_index.isin(v)]
        report[f"arm_{k}"] = dict(n=len(v), success_frac=round(float((sub.outcome == "success").mean()), 3))
    report["by_operator_noise"] = s.groupby("expert_noise").apply(
        lambda g: dict(n=len(g), success=round(float((g.outcome == "success").mean()), 3),
                       flagged=round(float(g.flagged.mean()), 3))).to_dict()
    (out / "curation_report.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
