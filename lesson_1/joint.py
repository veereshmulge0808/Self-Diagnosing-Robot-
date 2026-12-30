"""One swinging joint: a 30 cm leg with a 0.5 kg weight at the end. You do not need to change this file.

Angles are in radians inside the code.  0 = hanging straight down,  90 degrees = straight out to the front.
"""
import time
import mujoco
import numpy as np
from mujoco import viewer

XML = """
<mujoco>
  <option timestep="0.002" integrator="implicitfast"/>
  <visual><global offwidth="900" offheight="600"/></visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".8 .88 .95" width="64" height="64"/>
  </asset>
  <worldbody>
    <light pos="0 -2 2" dir="0 1 -1"/>
    <geom type="box" pos="0 0.05 0.5" size=".04 .02 .04" rgba=".2 .45 .8 1"/>
    <body pos="0 0 0.5">
      <joint name="joint" type="hinge" axis="0 -1 0" damping="0.02"/>
      <geom type="capsule" fromto="0 0 0 0 0 -.3" size=".012" mass="0.05" rgba=".95 .6 .2 1"/>
      <geom type="sphere" pos="0 0 -.3" size=".035" mass="0.5" rgba=".3 .3 .35 1"/>
    </body>
  </worldbody>
  <actuator>
    <motor joint="joint" ctrlrange="-5 5"/>
  </actuator>
</mujoco>
"""


class MotorOff:
    """A controller that never pushes."""

    def motor(self, angle, speed, target, dt):
        return 0.0


def simulate(controller, start_degrees, target_degrees, seconds=6, watch=False, weight=0.5, strength=1.0):
    """Run the loop: sense, decide, act. Returns the times and the angles in degrees.

    weight    kilograms at the end of the leg
    strength  1.0 = healthy motor, 0.6 = the motor gives only 60% of the push it is asked for
    """
    model = mujoco.MjModel.from_xml_string(XML.replace('mass="0.5"', f'mass="{weight}"'))
    model.actuator_gear[0, 0] = strength
    data = mujoco.MjData(model)
    data.qpos[0] = np.radians(start_degrees)
    target = np.radians(target_degrees)
    dt = model.opt.timestep
    times, angles = [], []

    def one_step():
        angle, speed = data.qpos[0], data.qvel[0]                   # sense
        data.ctrl[0] = controller.motor(angle, speed, target, dt)   # decide (the motor can push with 5 at most)
        mujoco.mj_step(model, data)                                 # act: physics moves 0.002 s forward
        times.append(data.time)
        angles.append(np.degrees(data.qpos[0]))

    steps = round(seconds / dt)
    if not watch:
        for _ in range(steps):
            one_step()
    else:
        with viewer.launch_passive(model, data, show_left_ui=False, show_right_ui=False) as window:
            window.cam.lookat[:] = 0, 0, .45
            window.cam.distance, window.cam.azimuth, window.cam.elevation = 1.3, 90, -5
            began = time.time()
            for i in range(steps):
                if not window.is_running():
                    break
                one_step()
                if i % 8 == 0:
                    window.sync()
                    time.sleep(max(0, data.time - (time.time() - began)))
    return np.array(times), np.array(angles)
