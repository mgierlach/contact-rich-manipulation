"""Train ACT (vision or vision+touch) on a tacsim LeRobot dataset, on Apple MPS.

usage: python scripts/train_act.py --data ../../data/tacsim-fragile-expert --variant vision_touch --steps 20000 \
           --out ../../runs/act_vision_touch_s0 --seed 0
"""
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np
import torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors
from touchpolicy.common import (
    ENV,
    VARIANTS,
    act_config,
    add_env_state,
    device,
    env_state_stats,
    grip_to_log,
    log_grip_stats,
    success_episodes,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--variant", choices=list(VARIANTS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--chunk", type=int, default=30)
    ap.add_argument("--n_action_steps", type=int, default=8)
    ap.add_argument("--dim_model", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_episodes", type=int, default=None)
    ap.add_argument("--grip_raw", action="store_true", help="old behaviour: gripper channel in raw (not log) space")
    ap.add_argument("--episodes_file", default=None,
                    help="JSON list of episode indices to train on (overrides the success-only default; used by A7)")
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    eps = json.loads(Path(a.episodes_file).read_text()) if a.episodes_file else success_episodes(a.data)
    if a.max_episodes:
        eps = eps[: a.max_episodes]
    repo = f"local/{Path(a.data).name}"
    ds = LeRobotDataset(repo, root=a.data, episodes=eps, video_backend="pyav",
                        delta_timestamps={"action": [k / 30 for k in range(a.chunk)]})
    cams = tuple(k.split(".")[-1] for k in ds.meta.features if k.startswith("observation.images."))
    size = ds.meta.features[f"observation.images.{cams[0]}"]["shape"][0]
    cfg = act_config(a.variant, cams, size, a.chunk, a.n_action_steps, dim_model=a.dim_model)

    stats = {k: dict(v) for k, v in ds.meta.stats.items()}
    if VARIANTS[a.variant]["touch"]:
        stats[ENV] = env_state_stats(stats)
    if not a.grip_raw:
        acts = np.stack([np.asarray(x) for x in ds.hf_dataset["action"]])
        stats["action"] = log_grip_stats(stats["action"], acts)
    stats_t = {k: {s: torch.as_tensor(np.asarray(x), dtype=torch.float32) for s, x in v.items()
                   if np.asarray(x).dtype.kind in "fiu"} for k, v in stats.items()}
    pre, _post = make_act_pre_post_processors(cfg, dataset_stats=stats_t)
    policy = ACTPolicy(cfg).to(device()).train()
    opt = torch.optim.AdamW([
        {"params": [p for n, p in policy.named_parameters() if "backbone" not in n and p.requires_grad]},
        {"params": [p for n, p in policy.named_parameters() if "backbone" in n and p.requires_grad],
         "lr": cfg.optimizer_lr_backbone},
    ], lr=cfg.optimizer_lr, weight_decay=cfg.optimizer_weight_decay)
    dl = torch.utils.data.DataLoader(ds, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                                     persistent_workers=a.workers > 0, pin_memory=False)
    meta = dict(vars(a), grip_log=not a.grip_raw, n_train_episodes=len(eps), n_frames=ds.num_frames, cameras=cams, image_size=size)
    (out / "train_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)

    step, t0, log = 0, time.time(), []
    while step < a.steps:
        for batch in dl:
            if VARIANTS[a.variant]["touch"]:
                batch = add_env_state(batch)
            if not a.grip_raw:
                batch["action"] = grip_to_log(batch["action"])
            batch = pre(batch)
            loss, info = policy.forward(batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 10.0)
            opt.step()
            step += 1
            if step % 200 == 0 or step == 1:
                row = dict(step=step, loss=float(loss), **{k: float(v) for k, v in info.items()},
                           sec=round(time.time() - t0))
                log.append(row); print(json.dumps(row), flush=True)
            if step >= a.steps:
                break
    policy.save_pretrained(out)
    with open(out / "stats.pkl", "wb") as f:
        pickle.dump(stats_t, f)
    (out / "train_log.json").write_text(json.dumps(log))
    print(f"saved {out} after {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
