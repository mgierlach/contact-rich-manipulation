"""Build a TouchVLA arm, optionally initialised from pretrained SmolVLA weights (lerobot/smolvla_base)."""
from __future__ import annotations

import torch
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from safetensors.torch import load_file

from .config import ARMS, arm_config
from .data import CAMS
from .modeling import TouchVLAPolicy

NEW_MODULES = ("tactile_enc", "tactile_gate", "force_head")


def make_policy(arm: str, chunk: int = 50, n_action_steps: int = 10, pretrained: str | None = "lerobot/smolvla_base",
                device: str = "cpu", image_size: int = 128, **kw) -> tuple[TouchVLAPolicy, dict]:
    force_ch = 1 if ARMS[arm]["force_out"] == "flow" else 0
    cfg = arm_config(
        arm,
        input_features={**{f"observation.images.{c}": PolicyFeature(FeatureType.VISUAL, (3, image_size, image_size))
                           for c in CAMS},
                        "observation.state": PolicyFeature(FeatureType.STATE, (7,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7 + force_ch,))},
        normalization_mapping={"VISUAL": NormalizationMode.IDENTITY, "STATE": NormalizationMode.IDENTITY,
                               "ACTION": NormalizationMode.IDENTITY},       # we normalise ourselves (data.Norm)
        chunk_size=chunk, n_action_steps=n_action_steps, load_vlm_weights=False, device=device, **kw)
    policy = TouchVLAPolicy(cfg)
    report = {"pretrained": pretrained, "missing": [], "unexpected": []}
    if pretrained:
        from huggingface_hub import hf_hub_download
        sd = load_file(hf_hub_download(pretrained, "model.safetensors"))
        res = policy.load_state_dict(sd, strict=False)
        report["missing"] = [k for k in res.missing_keys]
        report["unexpected"] = list(res.unexpected_keys)
        bad = [k for k in res.missing_keys if not any(m in k for m in NEW_MODULES)]
        if bad or res.unexpected_keys:
            raise RuntimeError(f"weight mismatch: missing {bad[:5]}, unexpected {list(res.unexpected_keys)[:5]}")
    return policy.to(torch.device(device)), report
