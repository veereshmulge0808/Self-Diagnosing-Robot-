"""The two training grounds of the robot: one for walking, one for getting up after a fall.

Each one decides how practice starts, what the networks may see, and what gives reward.
"""
from pathlib import Path
import numpy as np
from sim import BELIEF, CAUGHT, DEAD, DECISION, FRAME, ICE, LOST, WEAK, Robots, belief_of
from body import STAND

MOMENTS = 3                                         # the network sees the last 3 moments
WALK_INPUT = MOMENTS * FRAME + 3 + BELIEF           # ... plus the order (3 numbers) and what it believes about its body
RISE_INPUT = MOMENTS * FRAME + BELIEF
POSTURE = np.tile([.3, .05, .05], 4)                 # how much each joint should stay near the standing pose (side, hip, knee)
REACH = 2.5                                         # getting up needs bigger movements than walking


# ---- left and right are mirror images -----------------------------------------------------------------
# Every list of numbers gets an order (which number moves where) and a sign (which numbers flip).
SWAP = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]       # motors: front left <-> front right, back left <-> back right
FLIP = [-1, 1, 1] * 4                               # sideways angles change their sign, hips and knees do not
LEGS = [1, 0, 3, 2]


def join(*parts):
    """Puts several mirrored lists behind each other."""
    order, sign, start = [], [], 0
    for o, s in parts:
        order += [start + k for k in o]
        sign += list(s)
        start += len(o)
    return np.array(order), np.array(sign, np.float32)


same = lambda n: (range(n), [1] * n)
TILT, SPIN, SPEED = (range(3), [1, -1, 1]), (range(3), [-1, 1, -1]), (range(3), [1, -1, 1])
JOINTS, SHARES, FEET = (SWAP, FLIP), (SWAP, [1] * 12), (LEGS, [1] * 4)
MOMENT = join(TILT, SPIN, JOINTS, JOINTS, JOINTS)                       # the 42 numbers of one moment
BODY_BELIEF = join(SHARES, FEET)
ORDER = (range(3), [1, -1, -1])                                         # forward, sideways, turn


class Practice:
    """What both training grounds share."""
    actions = 12

    def __init__(self, n, seconds, seed=0, damage=True, told=True, robots=None):
        self.robots = robots or Robots(n, seed)
        self.n, self.rng, self.length = n, np.random.default_rng(seed + 1000), int(seconds / DECISION)
        self.damage, self.told = damage, told       # can the robot get damaged?  is it told what is broken?
        self.clock = np.zeros(n, int)
        self.seen = np.zeros((n, MOMENTS, FRAME), np.float32)
        self.belief = np.zeros((n, BELIEF), np.float32)
        self.truth = np.zeros((n, BELIEF), np.float32)
        self.before = np.zeros((n, 12), np.float32)
        self.sums, self.counted = {}, 0
        self.skill, self.quality, self.moments = np.full(CAUGHT, .5), np.zeros(n), np.zeros(n)

    def remember(self, fresh=None):
        """Adds the newest moment to the short memory."""
        now = self.robots.feel()
        self.seen = np.roll(self.seen, 1, axis=1)
        self.seen[:, 0] = now
        if fresh is not None:
            self.seen[fresh] = now[fresh][:, None]

    def pick_problem(self):
        """30% of the robots stay healthy (or meet ice). The others get a damage, and a damage that still goes badly is picked more often."""
        dice, rng = self.rng.random(), self.rng
        if not self.damage:
            return ICE if dice < .1 else 0
        if dice < .3:
            return ICE if dice < .06 else 0
        group = rng.choice(3, p=[.25, .45, .3])                     # weak motor, dead motor, lower leg missing
        kinds = np.arange(*[(WEAK, DEAD), (DEAD, LOST), (LOST, CAUGHT)][group])
        chance = 1.05 - self.skill[kinds]
        return int(rng.choice(kinds, p=chance / chance.sum()))

    def learn_skill(self, i, answer, quality):
        """Remembers how well the robot copes with each damage (0 = not at all, 1 = perfectly)."""
        self.skill[answer] += .02 * (quality - self.skill[answer])

    def mirrors(self):
        """How to swap left and right in what the actor sees, what the critic sees and in the action."""
        sees = [MOMENT] * MOMENTS + ([ORDER] if hasattr(self, "order") else []) + [BODY_BELIEF]
        return join(*sees), join(*sees, SPEED, FEET, same(1), SHARES, BODY_BELIEF, same(1)), join(JOINTS)

    def flags(self):
        """Which inputs are yes/no answers (what is broken): for the actor and for the critic."""
        seen, all_seen = (x.shape[1] for x in self.look())
        return np.arange(seen - BELIEF, seen), np.r_[seen - BELIEF:seen, all_seen - BELIEF - 1:all_seen - 1]

    def note(self, **values):
        """Averages for the training graph."""
        for name, value in values.items():
            self.sums[name] = self.sums.get(name, 0) + float(value)
        self.counted += 1

    def report(self):
        if self.damage:
            self.sums["weakest"], self.sums["skill"] = self.skill[1:].min() * max(self.counted, 1), self.skill[1:].mean() * max(self.counted, 1)
        out = {name: value / max(self.counted, 1) for name, value in self.sums.items()}
        self.sums, self.counted = {}, 0
        return out


class Walking(Practice):
    """Order: how fast to go forward, sideways and how fast to turn. Reward: do what was ordered, smoothly, without falling."""

    def __init__(self, n, seed=0, seconds=12, **options):
        super().__init__(n, seconds, seed, **options)
        self.robots.puddle = .7                         # the slippery floor is a puddle of 1.4 m: the robot has to get across it
        self.order = np.zeros((n, 3), np.float32)
        self.air, self.ground, self.feet_before = np.zeros((n, 4)), np.zeros((n, 4)), np.zeros((n, 4, 3))      # for each foot: seconds in the air, seconds on the ground
        self.problem, self.starts, self.hears = np.zeros(n, int), np.zeros(n, int), np.zeros(n, int)
        for i in range(n):
            self.restart(i)
        self.clock[:] = self.rng.integers(0, self.length, n)        # so that they do not all end at the same moment
        self.robots.step(np.zeros((n, 12)))
        self.remember(np.arange(n))

    def new_order(self, i):
        rng = self.rng
        self.order[i] = rng.uniform([-.35, -.2, -1.2], [.6, .2, 1.2])
        dice = rng.random()
        if dice < .1:
            self.order[i] = 0                                       # stand still
        elif dice < .4:
            self.order[i, 1:] = 0                                   # straight ahead or straight back
        elif dice < .6:
            self.order[i, :2] = rng.uniform(-.05, .15), 0           # turn (almost) on the spot
            self.order[i, 2] = rng.choice([-1, 1]) * rng.uniform(.4, 1.2)

    def restart(self, i):
        if 0 < self.robots.answer[i] < CAUGHT and self.moments[i] > 50:
            self.learn_skill(i, self.robots.answer[i], self.quality[i] / self.moments[i])
        self.quality[i] = self.moments[i] = 0
        self.robots.area[i] = self.rng.choice([1, 2.5])             # dense or loose rubble
        self.robots.fresh(i)
        self.robots.put(i)
        self.clock[i], self.air[i], self.ground[i], self.before[i], self.belief[i], self.truth[i] = 0, 0, 0, 0, 0, 0
        self.problem[i] = self.pick_problem()
        self.starts[i] = 1 if self.rng.random() < .5 else self.rng.integers(1, self.length // 2)
        never = self.rng.random() < .15                             # sometimes the robot never learns what is wrong
        self.hears[i] = 10 ** 9 if never or not self.told else self.starts[i] + self.rng.integers(0, 100)
        self.new_order(i)

    def look(self):
        see = np.concatenate([self.seen.reshape(self.n, -1), self.order, self.belief], 1)
        r = self.robots                                             # the critic may also see things a real robot cannot feel
        extra = np.concatenate([r.speed, r.touched, r.place[:, 2:3] * 5, r.share, self.truth, (r.answer == ICE)[:, None]], 1)
        return see, np.concatenate([see, extra], 1).astype(np.float32)

    def step(self, action):
        r = self.robots
        broken = r.step(action)
        self.clock += 1
        for i in np.where(self.clock == self.starts)[0]:
            if self.problem[i]:
                r.break_it(i, self.problem[i])
                self.truth[i] = belief_of(self.problem[i])
        for i in np.where(self.clock == self.hears)[0]:
            self.belief[i] = self.truth[i]
        reward, fell = self.score(action)
        fell |= broken
        over = self.clock >= self.length
        cut = over & ~fell
        done = fell | over
        self.before[:] = action
        for i in np.where(self.rng.random(self.n) < DECISION / 4)[0]:
            self.new_order(i)                                       # a new order about every 4 seconds
        for i in np.where(self.rng.random(self.n) < DECISION / 5)[0]:
            r.state[i, 20:23] += self.rng.uniform(-.35, .35, 3) * [1, 1, .3]    # somebody bumps into the robot
        rows = np.where(done)[0]
        for i in rows:
            self.restart(i)
        self.remember(rows)
        self.note(falls=fell.sum() / self.n / DECISION * 60)        # falls per robot per minute
        return reward, done, cut

    def hurt_legs(self):
        """True for every leg with a damaged motor or a missing lower part."""
        return (self.truth[:, :12].reshape(-1, 4, 3).max(2) > 0) | (self.truth[:, 12:] > 0)

    def score(self, action):
        r = self.robots
        speed, spin, moving = r.speed, r.spin, np.abs(self.order).max(1) > .05
        off = ((speed[:, :2] - self.order[:, :2]) ** 2).sum(1)
        turn_off = (spin[:, 2] - self.order[:, 2]) ** 2
        fell = (r.up < .5) | (r.place[:, 2] < .055)
        self.air += DECISION
        self.ground = (self.ground + DECISION) * r.touched
        landed = r.touched & (self.air > DECISION * 1.5)
        steps = ((np.minimum(self.air, .35) - .2) * landed).sum(1) * moving         # long steps are better than trembling
        self.air[r.touched] = 0
        lazy = ((self.ground > .5) & ~self.hurt_legs()).sum(1) * (np.abs(self.order[:, :2]).max(1) > .15)     # a healthy foot that never lifts is dragging
        slide = np.where(self.clock[:, None] > 2, np.linalg.norm(r.feet[:, :, :2] - self.feet_before[:, :, :2], axis=2) / DECISION, 0)
        slide = (np.minimum(slide, 1) * r.touched * (r.answer != ICE)[:, None]).sum(1)
        self.feet_before[:] = r.feet
        push = r.share * np.clip(5 * (STAND + .4 * action - r.joints) - .12 * r.joint_speed, -1.5, 1.5)
        straight, turning = np.exp(-off / .04), np.exp(-turn_off / .3)
        self.quality += (r.answer > 0) * (straight + turning) / 2 * ~fell
        self.moments += r.answer > 0
        reward = (.7 + 1.5 * straight + 1.25 * turning
                  - .6 * np.sqrt(off) - .6 * np.sqrt(turn_off)                      # also when it is far off, a little better must pay a little more
                  + 6.0 * steps - .25 * lazy - .25 * slide
                  - 1.0 * speed[:, 2] ** 2 - .03 * (spin[:, :2] ** 2).sum(1)
                  - 1.5 * (1 - r.up)
                  - .02 * ((action - self.before) ** 2).sum(1)
                  - .03 * (push ** 2).sum(1) - .0005 * np.abs(push * r.joint_speed).sum(1)
                  - ((r.joints - STAND) ** 2 @ POSTURE)
                  - .5 * ~moving * np.abs(action - self.before).mean(1)
                  - 3.0 * fell)
        self.note(speed_error=np.sqrt(off).mean(), turn_error=np.sqrt(turn_off).mean())
        return reward.astype(np.float32), fell


class Rising(Practice):
    """The robot starts on the ground, in any position. Reward: be upright and high, then hold the standing pose."""

    def __init__(self, n, seed=0, seconds=5, **options):
        super().__init__(n, seconds, seed, **options)
        self.fallen, self.walls = self.make_fallen(3072)
        self.up_before = np.zeros(n)
        rolls = Path(__file__).parent / "networks" / "rolls.npy"
        self.rolls = np.load(rolls) if rolls.exists() else None     # some practice starts halfway through a movement that is known to work
        self.strict = 0.0                               # how strongly violent movements are punished: grows from 0 to 1 while it practises
        for i in range(n):
            self.restart(i)
        self.clock[:] = self.rng.integers(0, self.length, n)
        self.robots.step(np.zeros((n, 12)))
        self.remember(np.arange(n))

    def make_fallen(self, count):
        """Drops robots in random positions, half of them beside a wall, and writes down how they lie on the ground and where the wall is."""
        rng, states, walls = self.rng, [], []
        r = Robots(256, 7, self.robots.base)
        while len(states) < count:
            wall = np.full((r.n, 3), np.nan)
            for i in range(r.n):
                r.fresh(i)
                r.put(i)
                q = rng.normal(size=4)
                r.state[i, 4:8] = q / np.linalg.norm(q)
                r.state[i, 3], r.state[i, 23:26] = .3, rng.normal(0, 3, 3)
                if i % 2:
                    way, far = rng.uniform(-np.pi, np.pi), rng.uniform(.12, .4)
                    r.block(i, far, way)
                    wall[i] = far * np.cos(way), far * np.sin(way), way
            goal = rng.normal(0, 1.2, (r.n, 12))
            for t in range(60):
                if t in (3, 10, 59):                            # some are still falling, some have just landed, some lie still
                    good = np.isfinite(r.state).all(1)
                    states += list(r.state[good].copy())
                    walls += list((wall - np.pad(r.state[:, 1:3], ((0, 0), (0, 1))))[good])        # seen from the robot
                r.step(goal if t < 40 else goal * .3)
        return np.array(states), np.array(walls)

    def restart(self, i):
        r = self.robots
        r.fresh(i)
        problem = self.pick_problem()
        r.put(i)
        halfway = self.rolls is not None and self.rng.random() < .3
        pool = self.rolls if halfway else self.fallen
        pick = self.rng.integers(len(pool))
        r.state[i] = pool[pick]
        r.state[i, 1:3] = 0
        r.state[i, 3] += .02
        if not halfway and self.rng.random() < .2:              # a helping hand: some robots start with a roll that was already begun
            r.state[i, 23] += self.rng.normal(0, 6)
        if halfway and self.rng.random() < .3:                  # often there is a wall right next to it, like in a corridor
            r.block(i, self.rng.uniform(.2, .4), self.rng.uniform(-np.pi, np.pi))
        elif not halfway and np.isfinite(self.walls[pick, 0]):
            r.block(i, 0, self.walls[pick, 2])
            r.models[i].geom_pos[r.wall, :2] = self.walls[pick, :2]
        if problem:
            r.break_it(i, problem)
        self.truth[i] = belief_of(problem)
        self.belief[i] = self.truth[i] if self.told and self.rng.random() > .25 else 0
        self.clock[i], self.before[i] = 0, 0

    def look(self):
        see = np.concatenate([self.seen.reshape(self.n, -1), self.belief], 1)
        r = self.robots
        extra = np.concatenate([r.speed, r.touched, r.place[:, 2:3] * 5, r.share, self.truth, self.clock[:, None] / self.length], 1)
        return see, np.concatenate([see, extra], 1).astype(np.float32)

    def step(self, action):
        r, action = self.robots, REACH * action
        broken = r.step(action)
        self.clock += 1
        up, high = (r.up + 1) / 2, np.clip(r.place[:, 2] / .165, 0, 1)
        standing = (r.up > .9) & (r.place[:, 2] > .12)
        pose = np.exp(-((r.joints - STAND) ** 2).sum(1) / 2)
        progress, self.up_before = up - self.up_before, up.copy()
        progress[self.clock <= 1] = 0
        reward = (10 * progress + up + up ** 2 * high + 1.5 * standing * pose + .5 * standing
                  - self.strict * (.003 * ((action - self.before) ** 2).sum(1) + .0008 * (r.joint_speed ** 2).sum(1))
                  - .3 * standing * (np.abs(r.spin).sum(1) * .2 + np.abs(r.speed).sum(1)))
        self.before[:] = action
        self.strict = min(1.0, self.strict + 1 / 12000)
        over = self.clock >= self.length
        if over.any():
            self.note(stood_up=standing[over].mean())
        rows = np.where(over | broken)[0]
        for i in rows:
            self.restart(i)
        self.remember(rows)
        return reward.astype(np.float32), over | broken, over & ~broken
