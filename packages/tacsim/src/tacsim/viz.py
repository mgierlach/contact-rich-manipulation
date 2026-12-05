"""Taxel heatmaps and episode GIFs: camera views + both pads (normal = colour, shear = arrow) + force trace."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# sequential single-hue ramp (light -> dark blue) for normal force
_RAMP = np.array([[247, 251, 255], [198, 219, 239], [107, 174, 214], [33, 113, 181], [8, 48, 107]], dtype=float)
INK, MUTED, GRID = (25, 25, 25), (102, 102, 102), (200, 200, 200)
ACCENT, TARGET = (244, 114, 48), (37, 125, 224)


def _ramp(v: np.ndarray) -> np.ndarray:
    v = np.clip(v, 0, 1) * (len(_RAMP) - 1)
    i = np.minimum(v.astype(int), len(_RAMP) - 2)
    t = (v - i)[..., None]
    return ((1 - t) * _RAMP[i] + t * _RAMP[i + 1]).astype(np.uint8)


def _font(size: int):
    try:
        return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def pad_image(tac_pad: np.ndarray, f_max: float, cell: int = 26) -> Image.Image:
    """tac_pad: (3 ch, 4 along, 3 across). Rows = along the finger (tip at the bottom), cols = across."""
    n, s1, s2 = tac_pad
    h, w = n.shape
    img = Image.new("RGB", (w * cell + 1, h * cell + 1), (255, 255, 255))
    d = ImageDraw.Draw(img)
    cols = _ramp(n / max(f_max, 1e-6))
    for i in range(h):
        for j in range(w):
            x0, y0 = j * cell, i * cell
            d.rounded_rectangle([x0 + 1, y0 + 1, x0 + cell - 1, y0 + cell - 1], radius=4, fill=tuple(cols[i, j]))
            sx, sy = s1[i, j], s2[i, j]
            mag = np.hypot(sx, sy)
            if mag > 0.02 * f_max:
                L = min(1.0, mag / (0.5 * f_max)) * cell * 0.45
                cx, cy = x0 + cell / 2, y0 + cell / 2
                ex, ey = cx + L * sx / mag, cy + L * sy / mag
                d.line([cx, cy, ex, ey], fill=ACCENT, width=2)
                d.ellipse([ex - 2, ey - 2, ex + 2, ey + 2], fill=ACCENT)
    return img


def force_plot(trace: list[tuple[float, float]], t: int, size=(256, 96), f_max: float = 10.0) -> Image.Image:
    img = Image.new("RGB", size, (255, 255, 255))
    d = ImageDraw.Draw(img)
    W, H = size
    pad_l, pad_b = 6, 14
    n = max(len(trace), 2)
    X = lambda k: pad_l + (W - pad_l - 4) * k / (n - 1)
    Y = lambda f: (H - pad_b) - (H - pad_b - 4) * min(f, f_max) / f_max
    d.line([pad_l, H - pad_b, W - 4, H - pad_b], fill=GRID, width=1)
    meas = [(X(k), Y(f)) for k, (f, _) in enumerate(trace[: t + 1])]
    tgt = [(X(k), Y(c)) for k, (_, c) in enumerate(trace[: t + 1]) if np.isfinite(c)]
    if len(tgt) > 1:
        d.line(tgt, fill=TARGET, width=1)
    if len(meas) > 1:
        d.line(meas, fill=INK, width=2)
    f = _font(10)
    d.text((pad_l, H - 12), "grip force (black) vs target (blue)", fill=MUTED, font=f)
    return img


def episode_frames(frames: list, force_trace: list, cams=("front", "wrist"), f_max: float | None = None,
                   title: str = "", every: int = 2, final_outcome: str | None = None) -> list[Image.Image]:
    """frames: ScriptedExpert.rollout(record=True) output."""
    tacs = np.stack([o["tactile"] for o, _, _ in frames])
    f_max = f_max or max(1.0, float(tacs[:, :, 0].max()))
    f_plot = max(1.0, float(np.nanmax([max(a, 0 if np.isnan(b) else b) for a, b in force_trace])) * 1.15)
    out, font, small = [], _font(13), _font(11)
    for t in range(0, len(frames), every):
        obs, _, info = frames[t]
        views = [Image.fromarray(obs[f"image_{c}"]).resize((192, 192)) for c in cams]
        pads = [pad_image(obs["tactile"][p], f_max) for p in (0, 1)]
        W = 192 * len(views) + 2 * (pads[0].width + 12) + 16
        canvas = Image.new("RGB", (W, 192 + 120), (255, 255, 255))
        d = ImageDraw.Draw(canvas)
        x = 0
        for c, v in zip(cams, views):
            canvas.paste(v, (x, 0)); d.text((x + 4, 4), c, fill=(255, 255, 255), font=small); x += 192
        x += 8
        for name, p in zip(("fixed pad", "moving pad"), pads):
            canvas.paste(p, (x, 24)); d.text((x, 6), name, fill=MUTED, font=small); x += p.width + 12
        d.text((192 * len(views) + 8, 24 + pads[0].height + 6), "colour = normal, arrow = shear", fill=MUTED, font=small)
        canvas.paste(force_plot(force_trace, t, size=(W - 260, 110), f_max=f_plot), (250, 198))
        d.text((6, 200), title, fill=INK, font=font)
        d.text((6, 222), f"phase: {info.get('phase', '')}", fill=MUTED, font=small)
        d.text((6, 238), f"grip {info['grip_force']:.1f} N", fill=MUTED, font=small)
        d.text((6, 254), f"crush at {info['instance']['crush']:.1f} N", fill=MUTED, font=small)
        if t + every >= len(frames):
            oc = final_outcome or info["outcome"]
            d.text((6, 276), f"outcome: {oc}", fill=ACCENT if oc != "success" else INK, font=font)
        out.append(canvas)
    return out


def save_gif(images: list[Image.Image], path: str | Path, fps: int = 15) -> Path:
    path = Path(path)
    images[0].save(path, save_all=True, append_images=images[1:], duration=int(1000 / fps), loop=0, optimize=True)
    return path
