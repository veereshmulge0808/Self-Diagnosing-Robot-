"""The sense of "something is wrong": two networks that listen to the robot's own body.

Namer    remembers what the robot felt and says what is probably wrong, with a percentage for every answer.
Expecter learned only from healthy robots how the next moment should feel. A big difference = surprise. It works for problems nobody ever showed it.
"""
import numpy as np
import torch
from torch import nn
from brain import HERE, Memory, decide
from ppo import DEVICE, Scale, layers
from sim import ANSWERS, BELIEF, BLOCKED, BODY, CAUGHT, DEAD, FRAME, ICE, LOST, WEAK, WORLD, Robots, belief_of

HEARS = FRAME + 3 + BELIEF                      # what both networks get every moment: feelings, the order and the belief
FELT = 30                                       # the part of the feelings that comes from sensors (the rest is the robot's own last decision)


class Namer(nn.Module):
    """A GRU: a network with a memory that it updates every moment."""

    def __init__(self, size=128, answers=len(ANSWERS)):
        super().__init__()
        self.scale, self.first = Scale(HEARS), nn.Sequential(nn.Linear(HEARS, size), nn.ELU())
        self.scale.plain = slice(HEARS - BELIEF, HEARS)         # what it already believes: yes/no inputs are not scaled
        self.memory, self.last = nn.GRU(size, size, batch_first=True), nn.Linear(size, answers)
        self.register_buffer("calm", torch.tensor(1.0))         # makes the percentages honest (set after training)

    def forward(self, x, memory=None):
        out, memory = self.memory(self.first(self.scale(x)), memory)
        return self.last(out) / self.calm, memory


class Expecter(nn.Module):
    """Predicts the next moment from the last three."""

    def __init__(self):
        super().__init__()
        inputs = 3 * FRAME + 3
        self.scale, self.net = Scale(inputs), layers(inputs, 256, 256, FELT)
        self.register_buffer("size", torch.ones(FELT))          # how large the error of each sensor normally is

    def forward(self, x):
        return x[:, :FELT] + self.net(self.scale(x))


class Feeling:
    """Both networks together, used live by n robots."""

    def __init__(self, n, namers=("namer_0", "namer_1", "namer_2"), expecter="expecter"):
        self.n, self.namers = n, []
        for name in namers:
            net = Namer().to(DEVICE)
            net.load_state_dict(torch.load(HERE / "networks" / f"{name}.pt", map_location=DEVICE, weights_only=True))
            self.namers.append(net.eval())
        self.expecter = Expecter().to(DEVICE)
        self.expecter.load_state_dict(torch.load(HERE / "networks" / f"{expecter}.pt", map_location=DEVICE, weights_only=True))
        self.memory = [torch.zeros(1, n, 128, device=DEVICE) for _ in self.namers]
        self.calm = [torch.zeros(1, n, 128, device=DEVICE) for _ in self.namers]            # the memory of the last moment at which all was well
        self.well = np.zeros(n)
        self.guess, self.surprise = None, np.ones(n)

    def forget(self, rows):
        """The problem is solved: go back to the memory of the last moment at which all was well."""
        for memory, calm in zip(self.memory, self.calm):
            memory[:, rows] = calm[:, rows]
        self.surprise[rows], self.well[rows] = 1, 0

    def listen(self, seen, order, belief):
        """seen: the last 3 moments. Returns the percentage of every answer and the surprise (1 = normal)."""
        with torch.no_grad():
            now = torch.as_tensor(np.concatenate([seen[:, 0], order, belief], 1), dtype=torch.float32, device=DEVICE)[:, None]
            chances = 0
            for i, net in enumerate(self.namers):
                out, self.memory[i] = net(now, self.memory[i])
                chances = chances + out[:, 0].softmax(1) / len(self.namers)
            if self.guess is not None:
                wrong = (((torch.as_tensor(seen[:, 0, :FELT], device=DEVICE) - self.guess) / self.expecter.size) ** 2).clamp(max=50).mean(1)
                self.surprise += .03 * (wrong.cpu().numpy() - self.surprise)            # a running average over about the last 0.7 seconds
            self.guess = self.expecter(torch.as_tensor(np.concatenate([seen.reshape(self.n, -1), order], 1), dtype=torch.float32, device=DEVICE))
            chances = chances.cpu().numpy()
            self.well = (self.well + 1) * (chances[:, 0] > .9)
            fine = torch.as_tensor(self.well % 50 == 49, device=DEVICE)                     # all was well for a second: remember this
            for memory, calm in zip(self.memory, self.calm):
                calm[:, fine] = memory[:, fine]
        return chances, self.surprise.copy()


# ---- examples to learn from ------------------------------------------------------------------------

def pick_answer(rng):
    dice = rng.random()
    if dice < .34:
        return 0
    if dice < .54:
        return rng.integers(WEAK, DEAD)
    if dice < .70:
        return rng.integers(DEAD, LOST)
    if dice < .78:
        return rng.integers(LOST, CAUGHT)
    if dice < .86:
        return rng.integers(CAUGHT, ICE)
    return ICE if dice < .92 else BLOCKED


class Trap:
    """Opens when the robot pulls the caught foot back the way it came."""

    def __init__(self, n):
        self.where, self.way, self.pulled = np.zeros((n, 2)), np.zeros((n, 2)), np.zeros(n)

    def catch(self, robots, i):
        self.where[i], self.way[i], self.pulled[i] = robots.place[i, :2], robots.ahead(i), 0

    def check(self, robots, i):
        back = ((self.where[i] - robots.place[i, :2]) * self.way[i]).sum()
        self.pulled[i] += .02 if back > .02 else 0
        return self.pulled[i] > .3


def new_order(rng):
    """The kinds of orders that come up in a mission: straight on, a curve, slowly, or turning on the spot."""
    dice, side = rng.random(), rng.choice([-1, 1])
    if dice < .4:
        return rng.uniform(.25, .5), 0, rng.uniform(-.2, .2)
    if dice < .7:
        return rng.uniform(.2, .5), rng.uniform(-.05, .05), side * rng.uniform(.2, 1.2)
    if dice < .85:
        return rng.uniform(.05, .3), 0, side * rng.uniform(0, 1.2)
    return 0, 0, side * rng.uniform(.4, 1.2)


def examples(walker, n, seed, pick=pick_answer, seconds=8, plan="mixed"):
    """n robots walk, something breaks, they react in different ways. Returns what they felt at every moment, what was really wrong,
    whether they were upright, and when things happened."""
    robots, rng, memory, trap = Robots(n, seed), np.random.default_rng(seed + 5), Memory(n), Trap(n)
    robots.area[:] = rng.choice([.8, 1.5, 2.5], n)
    if plan == "mixed":                                                                     # half of them walk in rubble that is up to three times as high
        robots.rubble[:] = np.where(rng.random(n) < .5, 1, rng.uniform(1, 3.4, n))
    problem = np.array([pick(rng) for _ in range(n)])
    order, belief, steps = np.zeros((n, 3), np.float32), np.zeros((n, BELIEF), np.float32), int(seconds * 50)
    speed = np.array([new_order(rng) for _ in range(n)]) if plan == "mixed" else np.stack([rng.uniform(.3, .45, n), np.zeros(n), np.zeros(n)], 1)
    breaks = rng.integers(40, 150, n)
    reacts = breaks + rng.integers(20, 120, n)
    ends = reacts + rng.integers(75, 140, n)
    reaction = {"mixed": rng.choice(3, n, p=[.3, .55, .15]), "walk": np.zeros(n, int), "back": np.ones(n, int)}[plan]       # 0 walk on, 1 back up, 2 stand still
    told = breaks + np.where(rng.random(n) < .2, rng.integers(50, 200, n), 10 ** 6)
    if plan != "mixed":
        breaks[:], reacts[:], ends[:], told[:] = 75, 150, 10 ** 6, 10 ** 6
    freed = np.full(n, 10 ** 6)
    for i in range(n):
        robots.fresh(i)
        robots.put(i)
        if problem[i] == 0 and rng.random() < .1 and plan == "mixed":                       # some healthy robots believe something wrong
            belief[i] = belief_of(rng.integers(WEAK, CAUGHT))
        if problem[i] in (BLOCKED, *range(CAUGHT, ICE)) and speed[i, 0] < .2:
            speed[i] = rng.uniform(.25, .5), 0, 0                                           # these two only matter to a robot that walks
    robots.step(np.zeros((n, 12)))
    memory.add(robots.feel(), np.arange(n))
    heard, truth, alive, up = np.zeros((n, steps, HEARS), np.float32), np.zeros((n, steps), np.int64), np.ones((n, steps), bool), np.ones(n, bool)
    for t in range(steps):
        for i in np.where((breaks == t) & (problem > 0))[0]:
            robots.break_it(i, problem[i])
            trap.catch(robots, i)
            if problem[i] == BLOCKED and plan == "mixed":
                speed[i] = rng.uniform(.25, .5), 0, rng.uniform(-.2, .2)                    # it must walk into the wall to be able to feel it
        for i in np.where(told == t)[0]:
            belief[i] = belief_of(problem[i])
        for i in np.where((robots.answer >= CAUGHT) & (robots.answer < ICE) & (freed > t))[0]:
            if trap.check(robots, i):
                robots.models[i].eq_active0[:] = 0
                freed[i] = t
        if plan == "mixed":
            near_wall = (problem == BLOCKED) & (t >= breaks)
            for i in np.where((rng.random(n) < .01) & ~near_wall)[0]:                       # a new order about every 2 seconds
                speed[i] = new_order(rng)
        order[:] = speed
        react = (t >= reacts) & (t < ends)
        order[react & (reaction == 1)] = np.stack([-rng.uniform(.2, .3, n), np.zeros(n), np.zeros(n)], 1)[react & (reaction == 1)] if plan == "mixed" else (-.25, 0, 0)
        order[react & (reaction == 2)] = 0
        heard[:, t] = np.concatenate([memory.seen[:, 0], order, belief], 1)
        truth[:, t] = np.where(t >= breaks, problem, 0)
        up &= (robots.up > .5) & (robots.place[:, 2] > .05)
        alive[:, t] = up
        robots.step(decide(walker, memory.seen, order, belief))
        memory.add(robots.feel())
    away = np.where(reaction > 0, reacts, 10 ** 6)                                          # from here until "ends" the robot is not pushing forward
    return heard, truth, alive, dict(breaks=breaks, freed=freed, away=away, ends=ends)
