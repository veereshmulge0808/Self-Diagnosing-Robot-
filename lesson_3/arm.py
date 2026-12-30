"""The arm of lesson 2, now with two motors. It lies on a table, so gravity does not pull it sideways.

Its state is 4 numbers: angle 1, angle 2, speed 1, speed 2. Its action is 2 numbers: how hard each motor pushes.
"""
import mujoco
import numpy as np

XML = """
<mujoco>
  <option timestep="0.005" gravity="0 0 0" integrator="implicitfast"/>
  <default><joint type="hinge" axis="0 0 1" damping="0.03"/></default>
  <worldbody>
    <body>
      <joint name="joint1"/>
      <geom type="capsule" fromto="0 0 0 .3 0 0" size=".014" mass=".3"/>
      <body pos=".3 0 0">
        <joint name="joint2" range="-2.4 2.4" limited="true"/>
        <geom type="capsule" fromto="0 0 0 .2 0 0" size=".011" mass=".2"/>
        <geom name="hand" type="sphere" pos=".2 0 0" size=".02" mass=".15"/>
        <site name="hand" pos=".2 0 0"/>
      </body>
    </body>
    <site name="post" pos="0 -.5 0"/>
  </worldbody>
  <tendon><spatial name="rubber band" stiffness="0" springlength="0 .1"><site site="post"/><site site="hand"/></spatial></tendon>
  <actuator><motor joint="joint1"/><motor joint="joint2"/></actuator>
</mujoco>
"""
MOMENT = 10                     # one moment = 10 steps of the simulator = 0.05 seconds
HARDEST = np.array([.35, .15])  # the hardest push of each motor

PROBLEMS = {                    # what can go wrong, and whether it is the arm itself or the world around it
    "healthy": "nothing", "motor 2 at 60%": "me", "motor 1 at 80%": "me", "stiff joint 2": "me",
    "holding a 0.2 kg weight": "world", "pulled by a rubber band": "world",
}


class Arm:
    def __init__(self, problem="healthy", seed=0):
        self.model = mujoco.MjModel.from_xml_string(XML)
        self.data, self.rng = mujoco.MjData(self.model), np.random.default_rng(seed)
        self.strength = np.ones(2)
        if problem == "motor 2 at 60%":
            self.strength[1] = .6
        if problem == "motor 1 at 80%":
            self.strength[0] = .8
        if problem == "stiff joint 2":
            self.model.dof_damping[1] = .1
        if problem == "holding a 0.2 kg weight":
            self.model.body_mass[2] += .2
            self.model.body_ipos[2][0] = (.2 * .1 + .15 * .2 + .2 * .2) / .55       # the balance point moves towards the hand
        if problem == "pulled by a rubber band":
            self.model.tendon_stiffness[0] = 1.5

    def state(self):
        return np.concatenate([self.data.qpos, self.data.qvel])

    def move(self, push):
        self.data.ctrl[:] = push * self.strength
        mujoco.mj_step(self.model, self.data, MOMENT)
        return self.state() + self.rng.normal(0, [.001, .001, .01, .01])            # the sensors are slightly wrong


def collect(count, problem="healthy", seed=0, harder=1.0):
    """The arm pushes at random and writes down: what it felt and did (6 numbers), and how much its speeds changed (2 numbers)."""
    arm, rng = Arm(problem, seed), np.random.default_rng(seed + 100)
    x, y, now, push = [], [], arm.state(), np.zeros(2)
    for i in range(count):
        if i % 4 == 0:
            push = rng.uniform(-1, 1, 2) * HARDEST * harder
        after = arm.move(push)
        x.append([np.sin(now[1]), np.cos(now[1]), now[2] / 5, now[3] / 5, push[0] / HARDEST[0], push[1] / HARDEST[1]])
        y.append((after[2:] - now[2:]) / 2)
        now = after
        if abs(arm.data.qvel).max() > 12:                                           # spinning too fast: start again
            mujoco.mj_resetData(arm.model, arm.data)
            now = arm.state()
    return np.array(x), np.array(y)
