"""Exam for the walking networks: every kind of damage, new robots, 20 seconds of walking forward at 0.4 m/s.

python exam_walk.py            compares all walking networks that exist in the networks folder
"""
import json
from pathlib import Path
import numpy as np
from brain import Memory, decide, load
from sim import CAUGHT, DEAD, ICE, LOST, WEAK, Robots, belief_of

GROUPS = {"healthy": [0], "weak motor": range(WEAK, DEAD), "dead motor": range(DEAD, LOST), "lower leg missing": range(LOST, CAUGHT), "ice": [ICE]}
SECONDS, ORDER = 20, (.4, 0, 0)


def exam(name, tell=True, each=60, seed=500, order=ORDER, seconds=SECONDS):
    """Returns for every group: share that never fell, metres walked in the wanted direction, average speed error."""
    actor, out = load(name), {}
    for group, answers in GROUPS.items():
        answers = np.resize(list(answers), each * (4 if len(answers) > 1 else 1))
        n = len(answers)
        robots, memory = Robots(n, seed), Memory(n)
        for i in range(n):
            robots.fresh(i)
            robots.put(i, heading=0)
        orders, belief, up = np.tile(order, (n, 1)), np.zeros((n, 16)), np.ones(n, bool)
        robots.step(np.zeros((n, 12)))
        memory.add(robots.feel(), np.arange(n))
        far = np.zeros(n)
        for t in range(int(seconds * 50)):
            if t == 50:                                         # after one second something breaks
                for i in np.where(answers)[0]:
                    robots.break_it(i, answers[i])
            if t == 100 and tell:                               # one second later the robot is told what
                belief = np.array([belief_of(a) for a in answers])
            robots.step(decide(actor, memory.seen, orders, belief))
            memory.add(robots.feel())
            up &= (robots.up > .5) & (robots.place[:, 2] > .05)
            far += up * robots.speed[:, 0] * .02
        out[group] = {"stayed up": up.mean(), "metres": far.mean(), "robots": n}
    return out


if __name__ == "__main__":
    results = {}
    print(f"{SECONDS} s with the order: {ORDER[0]} m/s forward ({SECONDS * ORDER[0]:.0f} m is perfect). In brackets: share of robots that never fell\n")
    print(f"{'network':28s}" + "".join(f"{g:>20s}" for g in GROUPS))
    for path in sorted((Path(__file__).parent / "networks").glob("walk_*.pt")):
        for tell in ((True, False) if "_told" in path.stem else (False,)):
            results[f"{path.stem}{'' if tell else ' (not told)' if '_told' in path.stem else ''}"] = r = exam(path.stem, tell)
            print(f"{list(results)[-1]:28s}" + "".join(f"{v['metres']:12.1f} m ({v['stayed up']:3.0%})" for v in r.values()), flush=True)
    json.dump(results, open(Path(__file__).parent / "results" / "exam_walk.json", "w"), indent=1)
