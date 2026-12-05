"""Generate a tacdata dataset in parallel shards and merge them (LeRobot aggregate + sidecar re-indexing).

  python scripts/shards.py generate --root ../../data/X --mode privileged --seeds 120:600 --shards 4 [generate.py args]
  python scripts/shards.py merge --out ../../data/X --parts ../../data/X_part0 ../../data/X_s120_270 ...

`generate` writes <root>_s<a>_<b> shard datasets (one process each) and then merges them, plus any `--extra` parts
given first (e.g. a dataset from an interrupted single-process run), into <root>.
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset


def merge(parts: list[Path], out: Path):
    if out.exists():
        raise SystemExit(f"{out} exists; refusing to overwrite")
    aggregate_datasets(repo_ids=[f"local/{p.name}" for p in parts], aggr_repo_id=f"local/{out.name}", roots=parts,
                       aggr_root=out)
    side, offset = [], 0
    for p in parts:
        m = pd.read_parquet(p / "meta" / "tacsim_episodes.parquet").sort_values("episode_index")
        n = LeRobotDataset(f"local/{p.name}", root=p).meta.total_episodes
        assert len(m) == n, f"{p}: sidecar has {len(m)} rows but dataset has {n} episodes"
        side.append(m.assign(episode_index=m.episode_index + offset, shard=p.name))
        offset += n
    pd.concat(side, ignore_index=True).to_parquet(out / "meta" / "tacsim_episodes.parquet", index=False)
    ds = LeRobotDataset(f"local/{out.name}", root=out, video_backend="pyav")
    assert ds.meta.total_episodes == offset
    ds[len(ds) - 1]                                            # decode the very last frame end to end
    print(f"merged {len(parts)} parts -> {out}: {offset} episodes, {len(ds)} frames")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--root", required=True)
    g.add_argument("--seeds", required=True, help="a:b, half-open")
    g.add_argument("--shards", type=int, default=4)
    g.add_argument("--extra", nargs="*", default=[], help="existing parts to merge first")
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    m.add_argument("--parts", nargs="+", required=True)
    a, rest = ap.parse_known_args()
    if a.cmd == "merge":
        merge([Path(p) for p in a.parts], Path(a.out))
        return
    root = Path(a.root)
    lo, hi = (int(x) for x in a.seeds.split(":"))
    step = -(-(hi - lo) // a.shards)
    procs, parts = [], []
    for s0 in range(lo, hi, step):
        n = min(step, hi - s0)
        part = root.with_name(f"{root.name}_s{s0}_{s0 + n}")
        parts.append(part)
        if (part / "meta" / "tacsim_episodes.parquet").exists():
            continue                                           # finished in an earlier attempt
        shutil.rmtree(part, ignore_errors=True)
        procs.append(subprocess.Popen([sys.executable, "scripts/generate.py", "--root", str(part), "--n", str(n),
                                       "--seed0", str(s0), *rest]))
    codes = [p.wait() for p in procs]
    if any(codes):
        raise SystemExit(f"shard failures: {codes}")
    merge([Path(p) for p in a.extra] + parts, root)


if __name__ == "__main__":
    main()
