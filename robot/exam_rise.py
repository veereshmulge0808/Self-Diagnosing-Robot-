"""Exam for getting up: new robots, lying still in random positions, healthy or damaged.   python exam_rise.py"""
import json
import numpy as np
from brain import HERE, Memory, decide, load
from exam_walk import GROUPS
from practice import REACH, Rising
from sim import Robots, belief_of

EACH, SECONDS = 240, 6
actor, out, rng = load("rise_told_0"), {}, np.random.default_rng(77)


def exam(answers, start, tell=True):
    """Share of robots that stand after 6 seconds, and the average time until they stood."""
    n = len(answers)
    robots, memory = Robots(n, 78), Memory(n)
    robots.state[:] = start
    robots.state[:, 3] += .01
    for i in np.where(answers)[0]:
        robots.break_it(i, answers[i])
    belief = np.array([belief_of(a) if tell else np.zeros(16) for a in answers])
    robots.step(np.zeros((n, 12)))
    memory.add(robots.feel(), np.arange(n))
    first = np.full(n, np.nan)
    for t in range(SECONDS * 50):
        robots.step(REACH * decide(actor, memory.seen, belief))
        memory.add(robots.feel())
        standing = (robots.up > .9) & (robots.place[:, 2] > .12)
        first[standing & np.isnan(first)] = t * .02
        first[~standing] = np.nan
    return standing, first


# robots that lie still: dropped in random positions, then two seconds without power in the motors
drop = Robots(2000, 79)
for i in range(drop.n):
    drop.put(i)
    q = rng.normal(size=4)
    drop.state[i, 4:8], drop.state[i, 3] = q / np.linalg.norm(q), .3
    drop.strength(i, np.zeros(12))
for _ in range(100):
    drop.step(np.zeros((drop.n, 12)))
up = drop.up
places = {"on its back": up < -.9, "on its side": np.abs(up) < .5, "on its belly": up > .9}
print(f"{'':20s}" + "".join(f"{p:>24s}" for p in places))
for group, answers in GROUPS.items():
    row = {}
    for place, rows in places.items():
        if rows.sum() < 10:
            continue
        start = drop.state[np.resize(np.where(rows)[0], EACH)]
        standing, first = exam(np.resize(list(answers), EACH), start)
        row[place] = dict(stands=float(standing.mean()), seconds=float(np.nanmedian(first)))
    out[group] = row
    print(f"{group:20s}" + "".join(f"{row[p]['stands']:14.0%} in {row[p]['seconds']:3.1f} s" if p in row else f"{'(never happens)':>24s}" for p in places), flush=True)
print("\nshare of the 2,000 dropped robots: " + ", ".join(f"{p} {rows.mean():.0%}" for p, rows in places.items()))
json.dump(out, open(HERE / "results" / "exam_rise.json", "w"), indent=1)
