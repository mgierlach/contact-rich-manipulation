"""Arm wiring tests on a tiny randomly initialised SmolVLA (2 VLM layers; downloads only the VLM config/tokenizer)."""
import pytest
import torch
from lerobot.configs.types import FeatureType, PolicyFeature
from touchvla.config import ARMS, arm_config
from touchvla.modeling import FORCE_TARGET, TACTILE_HIST, TouchVLAPolicy

B, CHUNK, H = 2, 8, 4


def tiny_policy(arm: str) -> TouchVLAPolicy:
    force_ch = 1 if ARMS[arm]["force_out"] == "flow" else 0
    cfg = arm_config(
        arm,
        input_features={"observation.images.front": PolicyFeature(FeatureType.VISUAL, (3, 64, 64)),
                        "observation.state": PolicyFeature(FeatureType.STATE, (7,))},
        output_features={"action": PolicyFeature(FeatureType.ACTION, (7 + force_ch,))},
        chunk_size=CHUNK, n_action_steps=CHUNK, num_vlm_layers=2, num_expert_layers=2, load_vlm_weights=False,
        resize_imgs_with_padding=(64, 64), tactile_history=H, n_tactile_tokens=2, num_steps=2, device="cpu")
    torch.manual_seed(0)
    return TouchVLAPolicy(cfg)


def batch(p: TouchVLAPolicy, touch_scale: float = 1.0) -> dict:
    g = torch.Generator().manual_seed(1)
    adim = p.config.output_features["action"].shape[0]
    tok = torch.randint(0, 1000, (B, p.config.tokenizer_max_length), generator=g)
    return {
        "observation.images.front": torch.rand(B, 3, 64, 64, generator=g),
        "observation.state": torch.randn(B, 7, generator=g),
        "observation.language.tokens": tok,
        "observation.language.attention_mask": torch.ones_like(tok, dtype=torch.bool),
        "action": torch.randn(B, CHUNK, adim, generator=g),
        TACTILE_HIST: touch_scale * torch.randn(B, H, 74, generator=g),
        FORCE_TARGET: torch.randn(B, CHUNK, generator=g),
    }


@pytest.fixture(scope="module", params=list(ARMS))
def arm(request):
    return request.param


def test_forward_backward_and_chunk_shapes(arm):
    p = tiny_policy(arm)
    b = batch(p)
    loss, ld = p.forward(b)
    assert torch.isfinite(loss)
    loss.backward()
    if ARMS[arm]["tactile_mode"] == "prefix":
        assert p.model.tactile_enc.net[0].weight.grad.abs().sum() > 0
    if ARMS[arm]["tactile_mode"] == "expert":
        assert p.model.tactile_gate.grad.abs().sum() > 0              # the gate learns to open
    if ARMS[arm]["force_out"] == "aux":
        assert "force_loss" in ld and p.model.force_head[0].weight.grad.abs().sum() > 0
    p.reset()
    out = p.predict_action_chunk({k: v for k, v in b.items() if k != "action"})
    want = 7 + (1 if ARMS[arm]["force_out"] != "none" else 0)
    assert out.shape == (B, CHUNK, want)


def test_touch_reaches_the_output():
    p = tiny_policy("V+T_in"); p.eval()
    noise = torch.randn(B, CHUNK, p.config.max_action_dim, generator=torch.Generator().manual_seed(3))
    outs = []
    for s in (1.0, 5.0):
        b = {k: v for k, v in batch(p, s).items() if k != "action"}
        p.reset(); outs.append(p.predict_action_chunk(b, noise=noise.clone()))
    assert (outs[0] - outs[1]).abs().max() > 1e-4


def test_expert_gate_starts_closed():
    """With the gate at 0 the expert arm is exactly SmolVLA: touch must not change the output at init."""
    p = tiny_policy("V+T_in(expert)"); p.eval()
    noise = torch.randn(B, CHUNK, p.config.max_action_dim, generator=torch.Generator().manual_seed(3))
    outs = []
    for s in (1.0, 5.0):
        b = {k: v for k, v in batch(p, s).items() if k != "action"}
        p.reset(); outs.append(p.predict_action_chunk(b, noise=noise.clone()))
    assert torch.allclose(outs[0], outs[1])
