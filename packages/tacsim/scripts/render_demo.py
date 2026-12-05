"""Render paired GIFs: the same hidden instance handled by vision_only vs privileged (or tactile_reactive)."""
import argparse

import numpy as np
import pandas as pd
from PIL import Image
from tacsim.env import TacSimEnv
from tacsim.expert import ScriptedExpert
from tacsim.viz import episode_frames, save_gif

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default="results/experts_fragile.csv")
ap.add_argument("--category", default="egg_carton")
ap.add_argument("--a", default="vision_only")
ap.add_argument("--b", default="privileged")
ap.add_argument("--out", default="results/demo")
a = ap.parse_args()

d = pd.read_csv(a.csv)
p = d.pivot_table(index=["seed", "category"], columns="mode", values="outcome", aggfunc="first").reset_index()
cand = p[(p.category == a.category) & (p[a.a] == "crushed") & (p[a.b] == "success")]
seed = int(cand.seed.iloc[0])
split = "fragile" if "fragile" in a.csv else "standard"
env = TacSimEnv(cameras=("front", "wrist"), image_size=192, split=split)
gifs, peaks = {}, {}
for mode in (a.a, a.b):
    env.reset(seed=seed)
    ex = ScriptedExpert(env, mode)
    frames, info = ex.rollout(record=True)
    imgs = episode_frames(frames, ex.force_trace, title=f"{mode} | {a.category.replace('_', ' ')}", every=2,
                          final_outcome=info["outcome"])
    gifs[mode] = imgs
    peaks[mode] = int(np.argmax([fi["grip_force"] for _, _, fi in frames])) // 2
    save_gif(imgs, f"{a.out}_{a.category}_{mode}.gif")
    print(mode, info["outcome"], "peak", round(info["peak_grip"], 2), "crush", round(info["instance"]["crush"], 2))
# side-by-side stills at the moment of peak force for each
stills = [gifs[m][min(peaks[m], len(gifs[m]) - 1)] for m in gifs]
w = max(s.width for s in stills)
sheet = Image.new("RGB", (w, sum(s.height for s in stills) + 8), (255, 255, 255))
y = 0
for s in stills:
    sheet.paste(s, (0, y)); y += s.height + 8
sheet.save(f"{a.out}_{a.category}_pair.png")
print("seed", seed)
