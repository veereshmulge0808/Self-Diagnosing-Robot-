"""Getting up beside a wall: robots stand 25 to 40 cm from a wall, somebody knocks them over, and then they have to get up.   python exam_rise_wall.py [network]"""
import json
import sys
import numpy as np
from brain import HERE, Memory, decide, load
from mission import SITTING, shake
from practice import REACH
from sim import CAUGHT, DEAD, LOST, Robots, belief_of


def exam(name, wall=True, shaking=True, n=600, seconds=20, seed=91):
    actor, robots, memory, rng = load(name), Robots(n, seed), Memory(n), np.random.default_rng(seed)
    answers = np.where(rng.random(n) < .5, 0, rng.integers(DEAD, CAUGHT, n))
    for i in range(n):
        robots.fresh(i)
        robots.put(i)
        way = rng.uniform(-np.pi, np.pi)
        if wall:
            robots.block(i, rng.uniform(.25, .4), way)
        if answers[i]:
            robots.break_it(i, answers[i])
        push = way + rng.normal(0, .8)                                      # mostly towards the wall
        robots.state[i, 20:26] = 1.5 * np.cos(push), 1.5 * np.sin(push), .5, *rng.normal(0, 9, 3)
    goal = rng.normal(0, 1.5, (n, 12))
    for t in range(75):
        robots.step(goal if t < 50 else .3 * goal)
    down = ~((robots.up > .8) & (robots.place[:, 2] > SITTING))
    memory.add(robots.feel(), np.arange(n))
    belief = np.array([belief_of(a) for a in answers])
    since, shakes, steady, done, phases = np.zeros(n), np.zeros(n, bool), np.zeros(n), np.full(n, np.inf), np.zeros((n, 12))
    for t in range(seconds * 50):
        now, action = t * .02, REACH * decide(actor, memory.seen, belief)
        if shaking:
            for i in np.where(~shakes & (now - since > 6) & ~np.isfinite(done))[0]:
                shakes[i], since[i], phases[i] = True, now, rng.uniform(0, 2 * np.pi, 12)
            stop = shakes & (now - since > 1)
            shakes[stop], since[stop] = False, now
            for i in np.where(shakes)[0]:
                action[i] = shake(now, phases[i])
        robots.step(action)
        memory.add(robots.feel())
        steady = np.where((robots.up > .9) & (robots.place[:, 2] > SITTING), steady + .02, 0)
        done = np.where((steady > .6) & ~np.isfinite(done), now, done)
    left = down & ~np.isfinite(done)
    return down.sum(), [float((done[down] < s).mean()) for s in (3, 6, 13, 20)], robots.up[left], robots.place[left, 2]


if __name__ == "__main__":
    name, out = sys.argv[1] if len(sys.argv) > 1 else "rise_told_0", {}
    print(f"{'':32s}{'robots that fell':>18s}" + "".join(f"{f'up after {s} s':>16s}" for s in (3, 6, 13, 20)))
    for title, wall, shaking in (("free floor", False, True), ("beside a wall, without shaking", True, False), ("beside a wall, with shaking", True, True)):
        count, share, up, high = exam(name, wall, shaking)
        out[title] = share
        print(f"{title:32s}{count:18d}" + "".join(f"{s:16.0%}" for s in share) + f"    still down: up {np.round(up[:8], 1)}  height {np.round(high[:8], 2)}", flush=True)
    json.dump(out, open(HERE / "results" / "exam_rise_wall.json", "w"), indent=1)
