"""Shared pieces for training and evaluating touch-ablation policies on tacsim data.

Variants (same data, same architecture; only the inputs differ):
  vision        images (front + wrist) + joint state
  vision_touch  + observation.environment_state = [72 taxels, 2 pad normal forces] (ACT's env-state token)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig

ENV = "observation.environment_state"
VARIANTS = {"vision": dict(touch=False), "vision_touch": dict(touch=True)}


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def add_env_state(batch: dict) -> dict:
    """Concatenate the tactile array and the pad forces into ACT's environment-state input."""
    batch[ENV] = torch.cat([batch["observation.tactile"], batch["observation.grip_force"]], dim=-1)
    return batch


def env_state_stats(stats: dict) -> dict:
    t, g = stats["observation.tactile"], stats["observation.grip_force"]
    return {k: np.concatenate([np.asarray(t[k]).reshape(-1), np.asarray(g[k]).reshape(-1)])
            for k in t if k in g and np.asarray(t[k]).size == 72}


def act_config(variant: str, cameras: tuple[str, ...], image_size: int, chunk: int, n_action_steps: int,
               dim_model: int = 256, **kw) -> ACTConfig:
    inputs = {f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, image_size, image_size)) for c in cameras}
    inputs["observation.state"] = PolicyFeature(FeatureType.STATE, (7,))
    if VARIANTS[variant]["touch"]:
        inputs[ENV] = PolicyFeature(FeatureType.ENV, (74,))
    return ACTConfig(
        input_features=inputs,
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7,))},
        chunk_size=chunk, n_action_steps=n_action_steps, dim_model=dim_model, dim_feedforward=4 * dim_model,
        n_encoder_layers=4, n_decoder_layers=1, optimizer_lr=1e-4, optimizer_lr_backbone=1e-5,
        normalization_mapping={"VISUAL": NormalizationMode.MEAN_STD, "STATE": NormalizationMode.MEAN_STD,
                               "ENV": NormalizationMode.MEAN_STD, "ACTION": NormalizationMode.MEAN_STD},
        device=str(device()), **kw)


def success_episodes(root: str | Path) -> list[int]:
    m = pd.read_parquet(Path(root) / "meta" / "tacsim_episodes.parquet")
    return m.loc[m.outcome == "success", "episode_index"].astype(int).tolist()
