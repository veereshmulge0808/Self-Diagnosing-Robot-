"""The robot's body and the things that can go wrong, described for the MuJoCo simulator.

Four legs with three motors each:
  side   swings the whole leg sideways
  hip    swings the whole leg forward and back
  knee   bends the lower leg
Lengths are in metres, weights in kilograms, angles in radians.
"""
import mujoco
import numpy as np

LEGS = ["front left", "front right", "back left", "back right"]
PLACES = [(.12, .08), (.12, -.08), (-.12, .08), (-.12, -.08)]       # where each leg sits on the body: forward, left
MOTORS = [f"{leg} {joint}" for leg in LEGS for joint in ("side", "hip", "knee")]
STAND = np.tile([0, .45, -.9], 4)                                   # the 12 joint angles of the standing pose
PUSH = 5.0                                                          # motor: newton-metres per radian of error (the P of lesson 1)
BRAKE = .12                                                         # motor: brake against speed (the D of lesson 1)
LIMIT = 1.5                                                         # the strongest push a motor can give
STEP = .004                                                         # one step of the simulator, in seconds
THINK = 5                                                           # the robot decides once every 5 steps: 50 times a second
RUBBLE = 40                                                         # loose blocks that can be placed on the floor


def body_xml(rubble=RUBBLE, extra="", cameras=""):
    legs = motors = grips = feet = ""
    for i, (x, y) in enumerate(PLACES):
        sideways = "-.5 2" if y > 0 else "-2 .5"
        legs += f'''
        <body name="upper{i}" pos="{x} {y} 0">
          <joint name="side{i}" axis="1 0 0" range="{sideways}"/>
          <joint name="hip{i}" axis="0 1 0" range="-2.2 2.2"/>
          <geom type="capsule" fromto="0 0 0 0 0 -.09" size=".012" mass=".06" rgba=".95 .6 .2 1"/>
          <body name="lower{i}" pos="0 0 -.09">
            <joint name="knee{i}" axis="0 1 0" range="-2.4 .3"/>
            <geom name="shin{i}" type="capsule" fromto="0 0 0 0 0 -.09" size=".01" mass=".05" rgba=".3 .3 .35 1"/>
            <site name="foot{i}" pos="0 0 -.09" size=".014" rgba="0 0 0 0"/>
          </body>
        </body>'''
        for joint in ("side", "hip", "knee"):
            motors += f'<position joint="{joint}{i}" kp="{PUSH}" kv="{BRAKE}" forcerange="-{LIMIT} {LIMIT}"/>\n'
        grips += f'<connect name="grip{i}" body1="lower{i}" body2="world" anchor="0 0 -.09" active="false" solref=".03 1"/>\n'
        feet += f'<touch name="touch{i}" site="foot{i}"/>\n'
    for i in range(4):
        feet += f'<framepos name="foot{i}" objtype="site" objname="foot{i}"/>\n'
    blocks = "".join(f'<geom name="block{i}" type="box" size=".06 .06 .02" pos="{i} 50 -1" rgba=".62 .58 .53 1"/>\n' for i in range(rubble))
    return f'''
    <mujoco>
      <compiler angle="radian"/>
      <option timestep="{STEP}" integrator="implicitfast"/>
      <statistic extent="1.5" center="0 0 .1"/>
      <visual>
        <map znear=".02" zfar="60"/>
        <global offwidth="1280" offheight="720"/>
        <headlight ambient=".45 .45 .45" diffuse=".35 .35 .35" specular="0 0 0"/>
        <quality shadowsize="4096"/>
      </visual>
      <default>
        <geom contype="2" conaffinity="1" friction=".8 .005 .0001"/>
        <joint type="hinge" limited="true" damping=".02" armature=".001"/>
        <default class="robot"><geom contype="1" conaffinity="2"/></default>
      </default>
      <asset>
        <texture name="floor" type="2d" builtin="checker" rgb1=".86 .88 .9" rgb2=".79 .82 .85" width="256" height="256"/>
        <material name="floor" texture="floor" texrepeat="2 2" texuniform="true"/>
        <texture type="skybox" builtin="gradient" rgb1="1 1 1" rgb2=".8 .88 .95" width="64" height="64"/>
      </asset>
      <worldbody>
        <light pos="0 -1 4" dir="0 .3 -1" diffuse=".6 .6 .6"/>
        <geom name="floor" type="plane" size="0 0 1" material="floor"/>
        {blocks}
        <geom name="wall" type="box" size=".04 .8 .2" pos="60 50 .2" rgba=".75 .45 .4 1"/>
        <geom name="ice" type="box" size=".5 .5 .002" pos="70 50 -.001" priority="1" friction=".1 .005 .0001" rgba=".55 .8 .95 1"/>
        <site name="post" pos="0 50 0"/>
        {extra}
        <body name="trunk" pos="0 0 .19" childclass="robot">
          <freejoint/>
          <geom name="trunk" type="box" size=".15 .07 .03" mass="1" rgba=".2 .45 .8 1"/>
          <geom name="nose" type="box" size=".012 .045 .018" pos=".155 0 .005" mass=".001" rgba=".1 .12 .2 1"/>
          <site name="middle" size=".01" rgba="0 0 0 0"/>
          <site name="tail" pos="-.15 0 0" size=".01" rgba="0 0 0 0"/>
          {cameras}{legs}
        </body>
      </worldbody>
      <tendon><spatial name="cable" stiffness="0" springlength="0 .05" width=".004" rgba=".1 .1 .1 1"><site site="post"/><site site="tail"/></spatial></tendon>
      <equality>{grips}</equality>
      <actuator>{motors}</actuator>
      <sensor>
        {feet}
        <velocimeter name="speed" site="middle"/>
      </sensor>
    </mujoco>'''


def make_body(**options):
    model = mujoco.MjModel.from_xml_string(body_xml(**options))
    model.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE  # because blocks and walls are moved later
    model.body_sameframe[model.body("trunk").id] = 0                # because the load is shifted later
    return model
