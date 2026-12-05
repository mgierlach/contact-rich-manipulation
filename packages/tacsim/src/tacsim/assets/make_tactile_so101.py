"""Generate so101_tactile.xml: Menagerie SO-101 + soft 3x4-taxel pads on both jaws.

Each pad = a thin non-colliding backing plate + 12 soft hemispherical bumps (one per taxel, 3 across x
4 along the finger), similar in spirit to a 12-taxel elastomer fingertip. Each bump creates its own contact,
so the touch_grid plugin (normal + 2 shear channels) bins it into its own taxel.

touch_grid (plugin/sensor/touch_grid.cc) bins contacts by azimuth atan2(x, -z) and elevation
atan2(y, sqrt(x^2+z^2)) in the site frame (it looks along the site's -z axis); `fov` is a HALF-angle.
Sites sit 12.5 mm behind the pad centre with -z pointing out of the face; site-x = across, site-y = along.

Collision bitmasks: taxels contype=conaffinity=2. Manipulated objects use 2/2 and the table 1/3, so objects
touch only the taxels (not the thin jaw plates / meshes), while the jaws still collide with the table.

Contact parameters: objects get priority 3 (scene.py), so the OBJECT's hidden friction and softness define
pad contacts. (Without priority MuJoCo takes the max friction of the pair, which would let the pads' own
friction override every object's.)
"""
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
SRC = HERE / "so101" / "so101.xml"
OUT = HERE / "so101" / "so101_tactile.xml"

ACROSS, ALONG = 3, 4
PITCH_ACROSS, PITCH_ALONG = 0.0053, 0.0055     # 16 mm x 22 mm active area
R_TAXEL, PROTRUDE = 0.0026, 0.0015             # bump radius, protrusion beyond the backing face
SITE_BACK = 0.0125                             # site distance behind the pad centre
FOV = "29 37"                                  # half-angles covering the taxel centres with margin

PAD_DEFAULT = """
    <default class="pad">
      <geom type="box" contype="0" conaffinity="0" rgba="0.12 0.12 0.12 1" mass="0.002" group="1"/>
    </default>
    <default class="taxel">
      <geom type="sphere" contype="2" conaffinity="2" condim="6" friction="1.2 5e-3 5e-4" solref="0.02 1"
        solimp="0.9 0.97 0.002" priority="2" rgba="0.2 0.2 0.2 1" mass="0.0001" group="1"/>
    </default>
"""


def _taxels(prefix: str, normal_axis: int, normal_sign: int, across_axis: int, along_axis: int, along_sign: int) -> str:
    lines = []
    for i in range(ACROSS):
        for j in range(ALONG):
            p = np.zeros(3)
            p[normal_axis] = normal_sign * (0.0015 + PROTRUDE - R_TAXEL)
            p[across_axis] = (i - (ACROSS - 1) / 2) * PITCH_ACROSS
            p[along_axis] = along_sign * (j - (ALONG - 1) / 2) * PITCH_ALONG
            lines.append(f'<geom name="{prefix}_t{i}{j}" class="taxel" size="{R_TAXEL}" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}"/>')
    return "\n".join(lines)


def _pad(name: str, pos: str, box: str, site_pos: str, orient: str, taxels: str, indent: str, extra: str = "",
         body_rot: str = "") -> str:
    body = f"""<body name="pad_{name}" pos="{pos}"{body_rot}>
  <geom name="pad_{name}" class="pad" size="{box}"/>
{taxels}
  <site name="taxels_{name}" pos="{site_pos}" {orient} size="0.002" group="4"/>{extra}
</body>"""
    return "\n" + "\n".join(indent + ln for ln in body.splitlines()) + "\n"


# fixed jaw (body 'gripper'): inner face +x, finger along -z, across = y
# 'grasp_face': centre of the fixed pad's contact surface (taxel tips), same orientation as 'gripperframe'
# (quat 1 0 1 0 in the gripper body): +x = approach (down), +z = closing direction (towards the moving jaw).
FIXED = _pad("fixed", "-0.0078 0 -0.082", "0.0015 0.008 0.011", f"{-SITE_BACK} 0 0", 'xyaxes="0 1 0 0 0 -1"',
             _taxels("fixed", 0, +1, 1, 2, -1), " " * 16,
             extra=f'\n  <site name="grasp_face" pos="{0.0015 + PROTRUDE:.4f} 0 0" quat="1 0 1 0" size="0.002" group="4"/>')
# moving jaw: inner face -x, finger along -y, across = z
# The moving jaw rotates, so a pad mounted flush is parallel to the fixed pad only when the jaw is closed
# (wedge angle ~= jaw angle). Pre-rotating it about the hinge axis by MOVING_PAD_TILT makes the pads parallel
# at ~0.4 rad opening (~37 mm), i.e. within +-6 deg for the 32-44 mm items in the object set.
MOVING_PAD_TILT = -0.40
MOVING = _pad("moving", "-0.0128 -0.068 0.01875", "0.0015 0.011 0.008", f"{SITE_BACK} 0 0", 'xyaxes="0 0 1 0 -1 0"',
              _taxels("moving", 0, -1, 2, 1, -1), " " * 18, body_rot=f' euler="0 0 {MOVING_PAD_TILT}"')

SENSORS = f"""
  <extension>
    <plugin plugin="mujoco.sensor.touch_grid"/>
  </extension>
  <sensor>
    <plugin name="touch_fixed" plugin="mujoco.sensor.touch_grid" objtype="site" objname="taxels_fixed">
      <config key="nchannel" value="3"/><config key="size" value="{ACROSS} {ALONG}"/><config key="fov" value="{FOV}"/><config key="gamma" value="0"/>
    </plugin>
    <plugin name="touch_moving" plugin="mujoco.sensor.touch_grid" objtype="site" objname="taxels_moving">
      <config key="nchannel" value="3"/><config key="size" value="{ACROSS} {ALONG}"/><config key="fov" value="{FOV}"/><config key="gamma" value="0"/>
    </plugin>
    <jointpos name="gripper_pos" joint="gripper"/>
    <actuatorfrc name="gripper_torque" actuator="gripper"/>
  </sensor>
"""


# wrist camera on the gripper housing, looking down the fingers at the grasp (like the SO-101 wrist-cam mount)
WRIST_CAM = """                <camera name="wrist" pos="0.05 0 -0.02" xyaxes="0 1 0 -0.899 0 0.438" fovy="75"/>
"""


def build(out: Path = OUT) -> Path:
    x = SRC.read_text()
    x = x.replace('<mujoco model="so101">', '<mujoco model="so101_tactile">', 1)
    x = x.replace('    <default class="sts3215">', PAD_DEFAULT + '    <default class="sts3215">', 1)
    anchor = "                <!-- Frame gripperframe -->"
    assert anchor in x
    x = x.replace(anchor, FIXED + WRIST_CAM + anchor, 1)
    anchor2 = '''                  <geom name="moving_jaw_box3" class="collision_gripper" type="box" size="0.001 0.005 0.006"
                    pos="-0.0093 -0.067 0.01875"/>'''
    assert anchor2 in x
    x = x.replace(anchor2, anchor2 + MOVING, 1)
    x = x.replace("  <actuator>", SENSORS + "\n  <actuator>", 1)
    out.write_text(x)
    return out


if __name__ == "__main__":
    print(build())
