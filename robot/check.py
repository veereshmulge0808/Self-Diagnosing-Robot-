"""Checks for the robot's code. Networks are not needed, only the simulator, the map and the learner.   python check.py"""
import mujoco
import numpy as np
import torch
from body import MOTORS, STAND
from building import Building, Map
from feel import Trap, examples
from mission import Mind, SYSTEMS, answer_name, side_of
from practice import MOMENT, Walking
from ppo import Actor, Scale, train
from sim import ANSWERS, BELIEF, BLOCKED, BODY, CABLE, CAUGHT, DEAD, ICE, JAMMED, LOST, WEAK, WORLD, Robots, belief_of, resize, turn_back

results = []


def check(name, good):
    results.append(bool(good))
    print(f"{'ok  ' if good else 'WRONG'} {name}")


print("The body and the simulator")
r = Robots(8, seed=1, messy=0)
for i in range(8):
    r.put(i, heading=0, wobble=0)
still = np.zeros((8, 12))
for _ in range(100):
    r.step(still)
check("a healthy robot stands still by itself", (r.up > .99).all() and (np.abs(r.place[:, 2] - .17) < .01).all())
check("all four feet touch the ground", r.touched.all())
check("standing upright it feels gravity straight down", np.allclose(r.feel()[:, :3], [0, 0, -1], atol=.02))
q = np.array([[np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]])
check("after a quarter turn to the left, the world's forward is on its right", np.allclose(turn_back(q, np.array([[1., 0, 0]])), [[0, -1, 0]], atol=1e-9))
knee = MOTORS.index("back left knee")
for i, answer in enumerate((0, WEAK + knee, DEAD + knee, LOST + 2, CAUGHT + 2, ICE, BLOCKED, JAMMED + knee)):
    r.break_it(i, answer)
swing = np.zeros((8, 12))
swing[:, knee] = 1.5
where, spread, miss = r.feet[:, 2].copy(), np.zeros(8), np.zeros(8)
for t in range(100):
    r.step(swing * np.sin(t / 8))
    spread = np.maximum(spread, np.abs(r.joints[:, knee] - STAND[knee]))
    miss += np.abs(r.joints[:, knee] - STAND[knee] - .6 * np.sin(t / 8)) / 100
check(f"a healthy knee follows its orders better than a weak or a dead one (average miss {miss[0]:.2f}, {miss[1]:.2f}, {miss[2]:.2f} rad)", miss[0] < miss[1] and miss[0] < miss[2])
check(f"a jammed knee moves less than a healthy one ({spread[7]:.2f} against {spread[0]:.2f} rad)", spread[7] < .7 * spread[0])
check("a caught foot stays where it is", np.linalg.norm(r.feet[4, 2] - where[4]) < .03)
check("a missing lower leg touches nothing", not r.touched[3, 2])
r.fresh(3)
check("a fresh robot is whole again", r.models[3].body_mass[r.lower[2]] > .04 and r.answer[3] == 0)

print("\nYes/no inputs")
ground = Walking(64, seed=3)
seen, all_seen = ground.look()
mine, all_mine = ground.flags()
check("the flags of the actor are the belief", np.array_equal(seen[:, mine], ground.belief))
check("the flags of the critic are the belief and the truth", np.array_equal(all_seen[:, all_mine], np.concatenate([ground.belief, ground.truth], 1)))
net = Scale(3)
net.plain = [2]
data = torch.randn(1000, 3) * 5
data[:, 2] = (torch.rand(1000) < .02).float()
net.learn(data)
check("a rare yes stays 1 and is not blown up", net(torch.tensor([[0., 0., 1.]]))[0, 2].item() < 1.05)

print("\nWalls and ice")
r = Robots(2, seed=0, messy=0)
for i in range(2):
    r.fresh(i)
    r.put(i, heading=0, wobble=0)
m = r.models[0]                                                         # robot 0 stands beside the far end of a 5 m wall, robot 1 has no wall
m.geom_pos[r.wall] = .5, 2.3, .15
resize(m, r.wall, (.03, 2.5, .15))
for t in range(100):
    for i in range(2):
        r.models[i].opt.gravity[:] = 9.81 * np.array([np.sin(1.0), 0, -np.cos(1.0)])        # tilt the world: they slide forward
    r.step(np.zeros((2, 12)))
check("a long wall stops a robot at its far end too", r.place[0, 0] < .6 and r.place[1, 0] > 1.5)
r = Robots(2, seed=0, messy=0)
for i in range(2):
    r.fresh(i)
    r.put(i, heading=0, wobble=0)
r.break_it(1, ICE)
r.models[1].geom_friction[r.ice, 0] = .1
for t in range(100):
    for i in range(2):
        r.models[i].opt.gravity[:] = 9.81 * np.array([0, np.sin(.2), -np.cos(.2)])
    r.step(np.zeros((2, 12)))
slide = .5 * 9.81 * (np.sin(.2) - .1 * np.cos(.2)) * 2 ** 2
check("on ice it slides as far as the physics formula says, on the floor it stays", abs(r.place[1, 1] - slide) < .1 and abs(r.place[0, 1]) < .1)

print("\nLeft and right")
seen, all_seen, act = Walking(4, seed=2).mirrors()
check("the mirror fits what the networks see", len(seen[0]) == 3 * 42 + 3 + 16 and len(all_seen[0]) == Walking(4, seed=2).look()[1].shape[1])
check("mirroring twice changes nothing", all((order[order] == np.arange(len(order))).all() and (sign * sign[order] == 1).all() for order, sign in (seen, all_seen, act)))
r, rng = Robots(2, seed=3, messy=0), np.random.default_rng(4)
for i in range(2):
    r.put(i, heading=0, wobble=0)
r.break_it(0, LOST + 2), r.break_it(1, LOST + 3)                        # back left is missing on one robot, back right on the other
for t in range(20):
    a = rng.normal(0, .5, 12)
    r.step(np.stack([a, a[act[0]] * act[1]]))
one, two = r.feel()
check("a mirrored robot with mirrored orders really moves like the mirror image", np.abs(one[MOMENT[0]] * MOMENT[1] - two).max() < .02)

print("\nWords and numbers")
check("there are 35 answers and each has its own name", len(ANSWERS) == 35 == len(set(ANSWERS)))
check("a dead motor and a missing leg give different beliefs", (belief_of(DEAD + 7) != belief_of(LOST + 2)).any() and belief_of(DEAD + 7)[7] == 1 and belief_of(LOST + 2)[14] == 1)
check("world problems do not change what it believes about its body", all(belief_of(a).sum() == 0 for a in range(CAUGHT, BLOCKED + 1)))
check("me or the world is right for every kind", [side_of(a) for a in (0, WEAK, DEAD, LOST, CAUGHT, ICE, BLOCKED, JAMMED, CABLE)] == ["fine", "me", "me", "me", "world", "world", "world", "me", "world"])
check("the two groups cover all answers except 'nothing'", BODY.stop - BODY.start + WORLD.stop - WORLD.start == len(ANSWERS) - 1)

print("\nThe map and A*")
long = lambda way: np.linalg.norm(np.diff(way, axis=0), axis=1).sum()
fine = safe = around = steps = True
for seed in range(25):
    b, m = Building(seed), None
    m = Map(b)
    way, careful = m.route(b.middle(b.home), b.middle(b.target)), m.route(b.middle(b.home), b.middle(b.target), careful=True)
    fine &= way is not None and np.linalg.norm(way[0] - b.middle(b.home)) < .15 and np.linalg.norm(way[-1] - b.middle(b.target)) < .15
    safe &= not any(m.closed[m.square(p)] for p in way)
    steps &= np.linalg.norm(np.diff(way, axis=0), axis=1).max() < .15
    rough = lambda w: sum(m.rough[m.square(p)] for p in w)
    around &= rough(careful) <= rough(way)
check("in 25 buildings there is a way from home to the target", fine)
check("no route goes through a wall", safe)
check("routes have no jumps", steps)
check("a careful robot never walks over more rubble than a healthy one", around)
m = Map(b)
way = m.route(b.middle(b.home), b.middle(b.target))
m.mark(way[len(way) // 2], .1, 50)
new = m.route(b.middle(b.home), b.middle(b.target))
check("after marking a place on the map, the route avoids it", not any(np.linalg.norm(p - way[len(way) // 2]) < .1 for p in new) or long(new) < 50)

print("\nThe learner")
s = Scale(3)
x = torch.randn(5000, 3) * torch.tensor([1., 5., .1]) + torch.tensor([0., 10., -3.])
s.learn(x[:2000]), s.learn(x[2000:])
check("inputs of any size are brought to average 0 and spread 1", torch.allclose(s(x).mean(0), torch.zeros(3), atol=.02) and torch.allclose(s(x).std(0), torch.ones(3), atol=.15))


class Copycat:
    """The simplest possible task: say the same number that you see."""
    n, actions = 256, 1

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.x = self.rng.uniform(-1, 1, (256, 1)).astype(np.float32)

    def look(self):
        return self.x, self.x

    def step(self, action):
        reward = -np.abs(action - self.x)[:, 0]
        self.x = self.rng.uniform(-1, 1, (256, 1)).astype(np.float32)
        return reward.astype(np.float32), np.zeros(256, bool), np.zeros(256, bool)


history = train(Copycat(), 60, hidden=(32,), entropy=0)[2]
check(f"PPO learns a simple task (reward {history[0]['reward']:.2f} -> {history[-1]['reward']:.2f}, 0 is perfect)", history[-1]["reward"] > history[0]["reward"] / 2)

print("\nThe mind")
b = Building(3)


def mind(chances, odd=1.0, seconds=6.0):
    """Lets a mind walk with fixed feelings, moving forward along its route."""
    m = Mind(b, SYSTEMS["full"], np.random.default_rng(0))
    for t in range(int(seconds * 10)):
        place = m.route[min(int(t * .4), len(m.route) - 1)] if m.state == "go" else m.here
        c = np.eye(35)[chances] if np.isscalar(chances) else chances
        m.think(t / 10, place, 0.0, 1.0, .17, c if t > 25 else np.eye(35)[0], odd if t > 25 else 1.0)
    return m


m = mind(0)
check("nothing wrong: it keeps going to the target", m.answer is None and not m.heading_home)
m = mind(DEAD + 7)
check("dead motor: it blames itself, changes its walk and goes home", m.side == "me" and m.belief[7] == 1 and m.heading_home and m.careful)
m = mind(BLOCKED)
check("blocked path: it blames the world, marks the map and still goes to the target", m.side == "world" and not m.heading_home and m.map.extra.max() > 0 and m.belief.sum() == 0)
m = mind(np.eye(35)[0], odd=20.0)
check("very strange but no known problem: it says it does not know, and goes home carefully", m.side == "unknown" and m.heading_home and m.careful)
m = mind(np.full(35, 1 / 35), seconds=9)
check("all answers equally likely: at first it walks on and keeps listening", m.side is None and m.unsure >= 1)
m = mind(np.full(35, 1 / 35), seconds=25)
check("still unsure after three tests: it says it does not know", m.side == "unknown" and m.heading_home)
m = Mind(b, SYSTEMS["full"], np.random.default_rng(0))
m.think(0, m.home, 0, 1, .17), m.think(.1, m.home, 0, -1, .03)
check("upside down: it starts to get up", m.state == "rise" and m.falls == 1)

print("\nAll checks pass." if all(results) else f"\n{results.count(False)} checks are WRONG.")
