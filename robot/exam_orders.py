"""Which orders can a damaged robot still follow?   python exam_orders.py [network]

For every kind of damage and every order: how much of the ordered movement really happens (100% = perfect, 0% = it stands still).
"""
import sys
import numpy as np
from brain import Memory, decide, load
from sim import ANSWERS, CAUGHT, DEAD, LOST, Robots, belief_of

ORDERS = {"forward 0.45": (.45, 0, 0), "forward 0.3": (.3, 0, 0), "back 0.25": (-.25, 0, 0), "turn left": (0, 0, 1.2), "turn right": (0, 0, -1.2),
          "bow left": (.2, 0, 1.2), "bow right": (.2, 0, -1.2)}


def follow(name, answers, tell=True, each=12, seconds=6):
    actor = load(name)
    todo = [(a, o) for a in answers for o in ORDERS for _ in range(each)]
    n = len(todo)
    robots, memory = Robots(n, 600), Memory(n)
    order = np.array([ORDERS[o] for _, o in todo])
    belief = np.array([belief_of(a) if tell else np.zeros(16) for a, _ in todo])
    for i in range(n):
        robots.fresh(i)
        robots.put(i)
    robots.step(np.zeros((n, 12)))
    memory.add(robots.feel(), np.arange(n))
    for i, (a, _) in enumerate(todo):
        if a:
            robots.break_it(i, a)
    done, up = np.zeros((n, 3)), np.ones(n, bool)
    for t in range(int(seconds * 50)):
        robots.step(decide(actor, memory.seen, order, belief))
        memory.add(robots.feel())
        up &= robots.up > .5
        if t >= 50:
            done += up[:, None] * np.stack([robots.speed[:, 0], robots.speed[:, 1], robots.spin[:, 2]], 1) / (seconds * 50 - 50)
    main = np.where(np.abs(order[:, 2]) > .1, done[:, 2] / np.where(order[:, 2] == 0, 1, order[:, 2]), done[:, 0] / np.where(order[:, 0] == 0, 1, order[:, 0]))
    return main.reshape(len(answers), len(ORDERS), each).mean(2)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "walk_told"
    answers = [0, *range(DEAD, CAUGHT)]
    table = follow(name, answers, tell="untold" not in name)
    print(f"{name:34s}" + "".join(f"{o:>14s}" for o in ORDERS))
    for a, row in zip(answers, table):
        print(f"{ANSWERS[a]:34s}" + "".join(f"{v:14.0%}" for v in row))
    print(f"{'average with damage':34s}" + "".join(f"{v:14.0%}" for v in table[1:].mean(0)) + f"   all: {table[1:].mean():.0%}, worst: {table[1:].min():.0%}")
