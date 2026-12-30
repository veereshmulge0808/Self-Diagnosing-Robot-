"""An arm with two parts, lying on a table and seen from above. You do not need to change this file.

Lengths are in centimetres. Angles are in radians: 3.14 is half a turn (180 degrees), 1.57 is a quarter turn (90 degrees).
"""
import time
import mujoco
import numpy as np
from mujoco import viewer

XML = """
<mujoco>
  <visual><headlight ambient=".5 .5 .5" diffuse=".5 .5 .5"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".85 .9 .95" width="64" height="64"/>
    <texture name="table" type="2d" builtin="checker" rgb1=".93 .94 .95" rgb2=".87 .89 .91" width="256" height="256"/>
    <material name="table" texture="table" texrepeat="12 12"/>
  </asset>
  <worldbody>
    <geom type="plane" size=".6 .6 .01" material="table"/>
    <body pos="0 0 .03">
      <joint name="joint1" type="hinge" axis="0 0 1"/>
      <geom type="cylinder" size=".025 .02" rgba=".3 .3 .35 1" mass=".1"/>
      <geom type="capsule" fromto="0 0 0 {part1} 0 0" size=".014" rgba=".95 .6 .2 1" mass=".1"/>
      <body pos="{part1} 0 0">
        <joint name="joint2" type="hinge" axis="0 0 1"/>
        <geom type="cylinder" size=".02 .018" rgba=".3 .3 .35 1" mass=".1"/>
        <geom type="capsule" fromto="0 0 0 {part2} 0 0" size=".011" rgba=".2 .45 .8 1" mass=".1"/>
        <geom name="hand" type="sphere" pos="{part2} 0 0" size=".02" rgba=".8 .2 .25 1" mass=".1"/>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


class Arm:
    def __init__(self, part1=30, part2=20, error=1.0, seed=0, watch=False):
        self.model = mujoco.MjModel.from_xml_string(XML.format(part1=part1 / 100, part2=part2 / 100))
        self.data = mujoco.MjData(self.model)
        self.error, self.rng, self.window = error, np.random.default_rng(seed), None
        mujoco.mj_forward(self.model, self.data)
        if watch:
            self.window = viewer.launch_passive(self.model, self.data, show_left_ui=False, show_right_ui=False)
            self.window.cam.lookat[:] = 0, .1, 0
            self.window.cam.distance, self.window.cam.azimuth, self.window.cam.elevation = 1.5, 90, -65

    def look(self, angle1, angle2):
        """Move the joints to these angles and look where the hand is. Returns x and y in centimetres.

        The eye is not perfect: every look is about 1 cm off.
        """
        goal = np.array([angle1, angle2])
        if self.window and self.window.is_running():
            start = self.data.qpos.copy()
            for part in np.linspace(0, 1, 30):
                self.data.qpos[:] = start + (goal - start) * part
                mujoco.mj_forward(self.model, self.data)
                self.window.sync()
                time.sleep(.015)
            time.sleep(.2)
        self.data.qpos[:] = goal
        mujoco.mj_forward(self.model, self.data)
        x, y = self.data.geom("hand").xpos[:2] * 100 + self.rng.normal(0, self.error, 2)
        return float(x), float(y)

    def close(self):
        if self.window:
            self.window.close()
