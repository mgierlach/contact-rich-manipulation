"""Build the tacsim MuJoCo model: tactile SO-101 on a table, a place tray, cameras, one body per category."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import mujoco

from .objects import CATEGORIES

ASSETS = Path(__file__).parent / "assets" / "so101"
TIMESTEP = 1 / 600          # 600 Hz physics
CONTROL_HZ = 30             # 20 substeps per control step
PARK = (2.0, 0.0, 0.05)     # inactive objects wait here
TRAY = (0.17, -0.16)        # place-target centre (x, y)


def _object_xml(i: int, name: str) -> str:
    # condim 4 (sliding + torsional) except spheres: condim 6 rolling friction is unstable when a cylinder rests
    # on its rim, but without it a sphere never stops rolling.
    # gravcomp="1e-6" makes MuJoCo count these bodies at compile time, so runtime gravcomp changes (used to
    # float parked objects) are honoured.
    c = CATEGORIES[name]
    size = " ".join(str(s) for s in c.size)
    rgba = " ".join(str(v) for v in c.rgba)
    x = PARK[0] + 0.3 * i
    condim = 6 if c.geom == "sphere" else 4   # spheres need rolling friction to come to rest
    ct = ca = 2
    grip = ""
    if c.geom == "cylinder":
        # Cylinder-vs-sphere-taxel contact goes through general convex collision and was numerically unstable
        # under high grip force (~25% of bottle episodes blew up). Split the bottle: the cylinder touches only
        # the table (flat base), and a same-radius capsule, inset from both ends, is what the fingers touch
        # (capsule-sphere contact is analytic).
        ct, ca = 0, 4      # bit 4 is the table's own bit: the cylinder touches nothing else (not the arm)
        r, hh = c.size
        grip = f"""
      <geom name="obj_{name}_grip" type="capsule" size="{r} {hh - r - 0.003}" rgba="0 0 0 0" mass="0.1"
        condim="4" friction="0.6 0.005 0.0005" solref="0.01 1" contype="2" conaffinity="2" priority="3"/>"""
    return f"""
    <body name="obj_{name}" pos="{x} {PARK[1]} {PARK[2]}" gravcomp="1e-6">
      <freejoint name="obj_{name}"/>
      <geom name="obj_{name}" type="{c.geom}" size="{size}" rgba="{rgba}" mass="0.1" condim="{condim}"
        friction="0.6 0.005 0.0005" solref="0.01 1" contype="{ct}" conaffinity="{ca}" priority="3"/>{grip}
    </body>"""


def scene_xml() -> str:
    objects = "".join(_object_xml(i, n) for i, n in enumerate(CATEGORIES))
    return f"""<mujoco model="tacsim">
  <include file="so101_tactile.xml"/>
  <option timestep="{TIMESTEP}" cone="elliptic" impratio="10">
    <flag autoreset="disable"/>
  </option>
  <visual><headlight diffuse="0.6 0.6 0.6" ambient="0.35 0.35 0.35" specular="0 0 0"/>
    <global offwidth="640" offheight="480"/></visual>
  <asset>
    <texture type="2d" name="wood" builtin="flat" rgb1="0.78 0.72 0.62" width="64" height="64"/>
    <material name="table" texture="wood" rgba="0.85 0.8 0.72 1"/>
  </asset>
  <worldbody>
    <light pos="0.3 0 1.2" dir="0 0 -1" directional="true" diffuse="0.6 0.6 0.6"/>
    <geom name="table" type="plane" size="0.6 0.6 0.02" material="table" contype="5" conaffinity="3" condim="3"/>
    <geom name="tray" type="box" size="0.05 0.05 0.001" pos="{TRAY[0]} {TRAY[1]} 0.001" rgba="0.3 0.7 0.35 1"
      contype="0" conaffinity="0"/>
    <camera name="front" pos="0.55 0.0 0.32" xyaxes="0 1 0 -0.5 0 0.85" fovy="55"/>
    <camera name="top" pos="0.2 0.0 0.65" xyaxes="0 -1 0 1 0 0" fovy="50"/>{objects}
  </worldbody>
</mujoco>"""


@lru_cache(maxsize=1)
def _xml_path() -> str:
    p = ASSETS / "tacsim_scene.xml"
    xml = scene_xml()
    if not p.exists() or p.read_text() != xml:
        # atomic: parallel workers must never read a half-written file
        tmp = p.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(xml)
        os.replace(tmp, p)
    return str(p)


def build_model() -> mujoco.MjModel:
    if not (ASSETS / "so101_tactile.xml").exists():
        from .assets.make_tactile_so101 import build
        build()
    return mujoco.MjModel.from_xml_path(_xml_path())
