"""Runs many robots at the same time, each in its own small world, and breaks them when asked.

One "step" here is one decision of the robot: 0.02 seconds.
"""
import copy
import mujoco
import numpy as np
from mujoco import rollout
from body import BRAKE, LEGS, LIMIT, MOTORS, PUSH, RUBBLE, STAND, STEP, THINK, make_body

FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS
THREADS = 12
DECISION = STEP * THINK                         # 0.02 s
FRAME = 42                                      # how many numbers the robot feels at one moment

# Every answer the robot can give to "what is wrong?"
ANSWERS = (["nothing"] + [f"weak {m} motor" for m in MOTORS] + [f"dead {m} motor" for m in MOTORS]
           + [f"{leg} lower leg missing" for leg in LEGS] + [f"{leg} foot caught" for leg in LEGS] + ["slippery floor", "path blocked"])
WEAK, DEAD, LOST, CAUGHT, ICE, BLOCKED = 1, 13, 25, 29, 33, 34      # where each group starts in the list above
BODY = slice(1, 29)                             # these answers mean "it is me"
WORLD = slice(29, 35)                           # these answers mean "it is the world around me"
JAMMED, CABLE = 100, 112                        # secret problems (jammed: 100 + motor). No network ever sees them in training
BELIEF = 16                                     # what the walking network is told about the body: 12 motors and 4 lower legs

CHANGES = ["body_mass", "body_inertia", "body_ipos", "geom_pos", "geom_quat", "geom_size", "geom_rbound", "geom_aabb", "geom_friction", "geom_rgba", "geom_contype", "geom_conaffinity",
           "actuator_gainprm", "actuator_biasprm", "actuator_forcerange", "dof_frictionloss", "eq_active0", "eq_data", "eq_solref", "tendon_stiffness", "site_pos"]


def belief_of(answer):
    """Turns an answer into the 16 numbers the walking network reads: 0 = fine, 0.6 = weak, 1 = dead or missing."""
    belief = np.zeros(BELIEF, np.float32)
    if WEAK <= answer < DEAD:
        belief[answer - WEAK] = .6
    elif DEAD <= answer < LOST:
        belief[answer - DEAD] = 1
    elif LOST <= answer < CAUGHT:
        belief[12 + answer - LOST] = 1
    return belief


def resize(model, geom, size):
    """Changes the size of a box. The simulator first asks "could these two touch at all?", with a ball and a box around each shape.
    They do not grow by themselves. If you forget them, robots walk through the ends of long walls."""
    model.geom_size[geom] = size
    model.geom_rbound[geom] = np.linalg.norm(size)
    model.geom_aabb[geom, 3:] = size


def turn_back(q, v):
    """Looks at the direction v (in the world) through the eyes of a body with orientation q."""
    w, u = q[:, :1], q[:, 1:]
    return v * (2 * w * w - 1) - 2 * w * np.cross(u, v) + 2 * u * (u * v).sum(1, keepdims=True)


class Robots:
    def __init__(self, n, seed=0, base=None, messy=1.0):
        self.n, self.rng, self.messy, self.puddle = n, np.random.default_rng(seed), messy, 30      # puddle: half the size of the slippery area (30 m = everywhere)
        self.base = base or make_body()
        self.models = [copy.copy(self.base) for _ in range(n)]
        self.original = {name: getattr(self.base, name).copy() for name in CHANGES}
        self.pool, self.workers = rollout.Rollout(nthread=THREADS), [mujoco.MjData(self.base) for _ in range(THREADS)]
        self.foot_geom = [self.base.geom(f"shin{i}").id for i in range(4)]
        self.lower = [self.base.body(f"lower{i}").id for i in range(4)]
        self.trunk = self.base.body("trunk").id
        self.blocks = [self.base.geom(f"block{i}").id for i in range(RUBBLE) if mujoco.mj_name2id(self.base, mujoco.mjtObj.mjOBJ_GEOM, f"block{i}") >= 0]
        self.wall, self.ice = self.base.geom("wall").id, self.base.geom("ice").id
        self.dofs = [self.base.joint(name).dofadr[0] for i in range(4) for name in (f"side{i}", f"hip{i}", f"knee{i}")]
        d = mujoco.MjData(self.base)
        d.qpos[7:], d.ctrl[:] = STAND, STAND
        for _ in range(500):
            mujoco.mj_step(self.base, d)
        d.time = 0
        self.standing = np.zeros(mujoco.mj_stateSize(self.base, FULL))
        mujoco.mj_getState(self.base, d, self.standing, FULL)
        self.state = np.tile(self.standing, (n, 1))
        self.sensors = np.zeros((n, self.base.nsensordata))
        self.last = np.zeros((n, 12), np.float32)
        self.gravity = np.tile([0., 0., -1.], (n, 1))
        self.offset = np.zeros((n, 18), np.float32)             # calibration errors of the sensors
        self.rubble = np.ones(n)                                # how high the loose blocks are: 1 = up to 2.5 cm, 3 = three times as high
        self.area = np.full(n, 2.5)                             # the loose blocks lie within this many metres: smaller = denser rubble
        self.answer = np.zeros(n, int)                          # the real problem of every robot (the robots do not know it)
        for i in range(n):
            self.fresh(i)

    # ---- the state of the robots -------------------------------------------------------------
    place = property(lambda self: self.state[:, 1:4])
    turn = property(lambda self: self.state[:, 4:8])
    joints = property(lambda self: self.state[:, 8:20])
    spin = property(lambda self: self.state[:, 23:26])
    joint_speed = property(lambda self: self.state[:, 26:38])
    touch = property(lambda self: self.sensors[:, :4])
    feet = property(lambda self: self.sensors[:, 4:16].reshape(-1, 4, 3))
    speed = property(lambda self: self.sensors[:, 16:19])
    up = property(lambda self: 1 - 2 * (self.state[:, 5] ** 2 + self.state[:, 6] ** 2))       # 1 = upright, 0 = on its side, -1 = upside down
    heading = property(lambda self: np.arctan2(2 * (self.state[:, 4] * self.state[:, 7] + self.state[:, 5] * self.state[:, 6]),
                                               1 - 2 * (self.state[:, 6] ** 2 + self.state[:, 7] ** 2)))

    def fresh(self, i, slope=5.0, blocks=True):
        """A new healthy robot, slightly different from all others, in a new world."""
        m, rng, much = self.models[i], self.rng, self.messy
        for name in CHANGES:
            getattr(m, name)[:] = self.original[name]
        scale = 1 + much * rng.uniform(-.25, .25)
        m.body_mass[self.trunk] *= scale
        m.body_inertia[self.trunk] *= scale
        m.body_ipos[self.trunk] = much * rng.uniform([-.03, -.015, 0], [.03, .015, .02])            # uneven load
        tilt, way = much * np.radians(rng.uniform(0, slope)), rng.uniform(0, 2 * np.pi)
        self.gravity[i] = np.sin(tilt) * np.cos(way), np.sin(tilt) * np.sin(way), -np.cos(tilt)    # a slope is the same as tilted gravity
        m.opt.gravity[:] = 9.81 * self.gravity[i]
        m.geom_friction[:, 0] = .8 + much * rng.uniform(-.3, .3)
        m.geom_friction[self.ice, 0] = .1
        self.strength(i, 1 + much * rng.uniform(-.15, .15, 12))
        if blocks and self.blocks:
            high = rng.choice([0, .5, 1]) * much                                                    # smooth, a bit rough or rough
            for b in self.blocks:
                thick = .02 * self.rubble[i]
                resize(m, b, (.06, .06, thick))
                m.geom_pos[b] = *(rng.uniform(-1, 1, 2) * self.area[i]), -thick + high * rng.uniform(0, .025 * self.rubble[i])
                angle = rng.uniform(0, np.pi)
                m.geom_quat[b] = np.cos(angle), 0, 0, np.sin(angle)
        self.offset[i] = much * rng.normal(0, 1, 18) * np.repeat([.015, .04, .025], [3, 3, 12])
        self.answer[i] = 0

    def strength(self, i, share):
        """How strong each of the 12 motors is: 1 = normal, 0 = dead."""
        m = self.models[i]
        self.share = getattr(self, "share", np.ones((self.n, 12)))
        self.share[i] = share
        m.actuator_gainprm[:, 0] = PUSH * self.share[i]
        m.actuator_biasprm[:, 1], m.actuator_biasprm[:, 2] = -PUSH * self.share[i], -BRAKE * self.share[i]
        m.actuator_forcerange[:] = LIMIT * np.stack([-self.share[i], self.share[i]], 1) - [1e-6, -1e-6]

    def put(self, i, x=0, y=0, heading=None, wobble=1.0):
        """Places robot i on its feet."""
        s, rng = self.standing.copy(), self.rng
        heading = rng.uniform(-np.pi, np.pi) if heading is None else heading
        s[1:4] = x, y, s[3] + .015
        s[4:8] = np.cos(heading / 2), 0, 0, np.sin(heading / 2)
        s[8:20] += wobble * rng.normal(0, .1, 12)
        s[20:26] = wobble * rng.normal(0, .1, 6)
        self.state[i], self.last[i] = s, 0

    def break_it(self, i, answer):
        """Something goes wrong with robot i or with its world. Nobody tells the robot."""
        m, rng = self.models[i], self.rng
        self.answer[i] = answer
        if WEAK <= answer < DEAD:
            share = self.share[i].copy()
            share[answer - WEAK] = rng.uniform(.2, .5)
            self.strength(i, share)
        elif DEAD <= answer < LOST:
            share = self.share[i].copy()
            share[answer - DEAD] = 0
            self.strength(i, share)
        elif LOST <= answer < CAUGHT:
            leg = answer - LOST
            m.body_mass[self.lower[leg]], m.body_inertia[self.lower[leg]] = 1e-4, 1e-7
            m.geom_contype[self.foot_geom[leg]] = m.geom_conaffinity[self.foot_geom[leg]] = 0
            m.geom_rgba[self.foot_geom[leg], 3] = 0                                                 # also invisible in films
        elif CAUGHT <= answer < ICE:
            leg = answer - CAUGHT
            m.eq_active0[leg] = 1
            m.eq_data[leg, 3:6] = self.feet[i, leg]
            m.eq_solref[leg, 0] = rng.uniform(.02, .08)
        elif answer == ICE:
            m.geom_pos[self.ice] = self.state[i, 1], self.state[i, 2], -.001
            resize(m, self.ice, (self.puddle, self.puddle, .002))                                   # it starts under the robot
            m.geom_friction[self.ice, 0] = rng.uniform(.05, .2)
        elif answer == BLOCKED:
            self.block(i, rng.uniform(.22, .4))
        elif JAMMED <= answer < CABLE:
            m.dof_frictionloss[self.dofs[answer - JAMMED]] = 5
        elif answer == CABLE:
            self.models[i].site_pos[m.site("post").id] = *(self.state[i, 1:3] - .2 * self.ahead(i)), .1
            m.tendon_stiffness[0] = rng.uniform(15, 35)

    def ahead(self, i):
        return np.array([np.cos(self.heading[i]), np.sin(self.heading[i])])

    def block(self, i, distance, way=None):
        """Puts a wall in front of robot i."""
        m = self.models[i]
        way = self.heading[i] if way is None else way
        m.geom_pos[self.wall, :2] = self.state[i, 1:3] + distance * np.array([np.cos(way), np.sin(way)])
        m.geom_quat[self.wall] = np.cos(way / 2), 0, 0, np.sin(way / 2)

    def let_go(self, i):
        """The trap opens and the foot is free again."""
        self.models[i].eq_active0[:] = 0
        self.answer[i] = 0

    # ---- time ----------------------------------------------------------------------------------
    def step(self, action):
        """The network's 12 numbers become wanted joint angles; the simulator then moves 0.02 s forward."""
        self.last[:] = action
        wanted = np.repeat((STAND + .4 * np.clip(action, -5, 5))[:, None], THINK, 1).astype(float)
        states, sensors = self.pool.rollout(self.models, self.workers, self.state, wanted)
        self.state[:], self.sensors[:] = states[:, -1], sensors[:, -1]
        broken = ~np.isfinite(self.state).all(1)
        if broken.any():                                        # the simulator can fail in rare cases: start that robot again
            self.state[broken] = self.standing
            self.sensors[broken] = 0
        self.touched = sensors[:, :, :4].max(1) > .1
        return broken

    def feel(self):
        """What a robot feels at this moment, with noise: tilt (3), turning speed (3), joint angles (12), joint speeds (12), its last decision (12)."""
        noise = self.messy * self.rng.standard_normal((self.n, 30)).astype(np.float32)
        tilt = turn_back(self.turn, self.gravity) + self.offset[:, :3] + .015 * noise[:, :3]
        spin = .25 * (self.spin + self.offset[:, 3:6] + .06 * noise[:, 3:6])
        joints = self.joints - STAND + self.offset[:, 6:18] + .01 * noise[:, 6:18]
        speeds = .05 * (self.joint_speed + .4 * noise[:, 18:30])
        return np.concatenate([tilt, spin, joints, speeds, .4 * self.last], 1).astype(np.float32)
