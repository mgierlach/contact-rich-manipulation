"""Roll out tacsim experts and write LeRobot v3 datasets with touch, force and outcome labels.

Per frame:   observation.state (7), observation.tactile (72), observation.grip_force (2),
             observation.images.<cam> (video), action (7: 6 joint targets + grip-torque fraction), phase.
Per episode: meta/tacsim_episodes.parquet with the outcome label, hidden instance physics, gripper gain, the
             expert mode and the seed, so failures can be filtered, weighted or used as negatives.
"""
from __future__ import annotations

import json
import signal
import time
from pathlib import Path

import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from tacsim.env import TacSimEnv
from tacsim.expert import ScriptedExpert

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
PADS, CHANNELS, ALONG, ACROSS = ["fixed", "moving"], ["normal", "shear_across", "shear_along"], 4, 3
TACTILE_NAMES = [f"{p}_{c}_a{i}_x{j}" for p in PADS for c in CHANNELS for i in range(ALONG) for j in range(ACROSS)]
PHASES = ["hover", "descend", "close", "lift", "carry", "lower", "release", "retreat", "settle", "home"]
FPS = 30


def task_text(category: str) -> str:
    return f"pick up the {category.replace('_', ' ')} and place it in the tray without crushing or dropping it"


def features(cameras: tuple[str, ...], image_size: int) -> dict:
    f = {
        "observation.state": {"dtype": "float32", "shape": (7,), "names": [*JOINTS, "gripper_torque"]},
        "observation.tactile": {"dtype": "float32", "shape": (72,), "names": TACTILE_NAMES},
        "observation.grip_force": {"dtype": "float32", "shape": (2,), "names": ["fixed_pad_normal", "moving_pad_normal"]},
        "action": {"dtype": "float32", "shape": (7,), "names": [*JOINTS, "grip_torque_fraction"]},
        # (2,) not (1,): LeRobot 0.4.4 maps (1,) to a scalar column but buffers 1-element arrays, which NumPy 2
        # refuses to convert. [phase index into PHASES, step within the phase]
        "phase": {"dtype": "int64", "shape": (2,), "names": ["phase_index", "step_in_phase"]},
    }
    for c in cameras:
        f[f"observation.images.{c}"] = {"dtype": "video", "shape": (image_size, image_size, 3),
                                        "names": ["height", "width", "channels"]}
    return f


def generate(root: str | Path, repo_id: str, n_episodes: int, mode: str = "privileged", split: str = "fragile",
             seed0: int = 0, cameras: tuple[str, ...] = ("front", "wrist"), image_size: int = 128,
             tactile_noise: dict | None = None, expert_noise: float = 0.0, vcodec: str = "h264") -> Path:
    root = Path(root)
    ds = LeRobotDataset.create(repo_id=repo_id, fps=FPS, features=features(cameras, image_size), root=root,
                               robot_type="so101_tactile_sim", use_videos=bool(cameras), vcodec=vcodec)
    env = TacSimEnv(cameras=cameras, image_size=image_size, split=split, tactile_noise=tactile_noise)
    rows, t0 = [], time.time()
    # finalize in `finally`: an interrupted run (exception, Ctrl-C, SIGTERM) still leaves a valid, shorter dataset.
    # (2026-12-05: three runs were killed mid-way and left unreadable parquet files without footers.)
    def _sigterm(*_):
        raise SystemExit(143)

    old = signal.signal(signal.SIGTERM, _sigterm)
    try:
        for k in range(n_episodes):
            seed = seed0 + k
            env.reset(seed=seed)
            ex = ScriptedExpert(env, mode, rng=np.random.default_rng(seed), noise=expert_noise)
            frames, info = ex.rollout(record=True)
            task = task_text(env.inst.category)
            prev, k_in = None, 0
            for obs, action, finfo in frames:
                ph = finfo.get("phase", "home")
                k_in = k_in + 1 if ph == prev else 0
                prev = ph
                tac = obs["tactile"]
                frame = {
                    "observation.state": obs["state"],
                    "observation.tactile": tac.reshape(-1).astype(np.float32),
                    "observation.grip_force": tac[:, 0].sum(axis=(1, 2)).astype(np.float32),
                    "action": np.asarray(action, dtype=np.float32),
                    "phase": np.array([PHASES.index(ph), k_in], dtype=np.int64),
                    "task": task,
                }
                for c in cameras:
                    frame[f"observation.images.{c}"] = obs[f"image_{c}"]
                ds.add_frame(frame)
            ds.save_episode()
            inst = info["instance"]
            rows.append(dict(episode_index=k, seed=seed, mode=mode, split=split, outcome=info["outcome"],
                             n_frames=len(frames), peak_grip=info["peak_grip"], max_slip=info["max_slip"],
                             grip_gain=info["grip_gain"], tactile_noise=json.dumps(tactile_noise or {}),
                             expert_noise=expert_noise, **{f"inst_{k2}": v for k2, v in inst.items()}))
            if (k + 1) % 50 == 0:
                el = time.time() - t0
                print(f"{repo_id}: {k + 1}/{n_episodes} episodes, {el:.0f}s, ETA {el / (k + 1) * (n_episodes - k - 1):.0f}s",
                      flush=True)
    finally:
        signal.signal(signal.SIGTERM, old)
        ds.finalize()
        pd.DataFrame(rows).to_parquet(root / "meta" / "tacsim_episodes.parquet", index=False)
    return root
