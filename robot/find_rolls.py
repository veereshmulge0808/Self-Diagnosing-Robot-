"""Finds a few ways to get up from upside down, by simple search. The get-up training then starts some practice runs in the middle of these movements.

Search (cross-entropy method): try 500 smooth random movements, keep the best 40, try 500 new ones like them, repeat.
It gives fixed movements that work from one position only. The network later learns to react to any position.
"""
import numpy as np
from sim import Robots

PEOPLE, BEST, KNOTS, MOVE, HOLD = 500, 40, 7, 100, 40


def play(robots, start, knots):
    """Plays movements (smooth lines between the knots), then stands still. Returns the score, who stands, and every state on the way."""
    robots.state[:] = start
    score, states = 0, []
    for t in range(MOVE + HOLD):
        x = min(t / MOVE * (KNOTS - 1), KNOTS - 1 - 1e-6)
        i = int(x)
        robots.step((knots[:, i] * (1 - x + i) + knots[:, i + 1] * (x - i)) * (t < MOVE))
        states.append(robots.state.copy())
        score = score + (robots.up + 1) / 2
    high = robots.place[:, 2]
    return score / (MOVE + HOLD) + robots.up + 5 * np.clip(high, 0, .15), (robots.up > .9) & (high > .12), np.array(states)


def search(robots, rng):
    robots.put(0)
    start = robots.state[0].copy()
    start[3], start[4:8], start[8:20], start[20:] = .05, [0, 1, 0, 0], rng.normal(0, .5, 12), 0
    robots.state[:] = start
    for _ in range(50):                                         # let it come to rest on its back
        robots.step(np.zeros((PEOPLE, 12)))
    start = robots.state[0].copy()
    middle, spread = np.zeros((KNOTS, 12)), np.full((KNOTS, 12), 2.5)
    for round_ in range(25):
        knots = np.clip(middle + spread * rng.normal(size=(PEOPLE, KNOTS, 12)), -5, 5)
        score, stands, states = play(robots, start, knots)
        top = np.argsort(-score)[:BEST]
        middle, spread = knots[top].mean(0), .3 * spread + .7 * knots[top].std(0) + .05
    return stands.mean(), states[:, top[stands[top]][:5]]       # the five best that really stand


if __name__ == "__main__":
    robots, found = Robots(PEOPLE, 1, messy=0), []
    for seed in range(8):
        share, states = search(robots, np.random.default_rng(seed))
        found.append(states.reshape(-1, states.shape[-1]))
        print(f"search {seed + 1}: {share:4.0%} of the last tries end standing, {states.shape[1]} movements kept", flush=True)
    np.save("networks/rolls.npy", np.concatenate(found).astype(np.float32))
