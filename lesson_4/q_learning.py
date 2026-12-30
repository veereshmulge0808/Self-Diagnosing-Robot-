"""Q-learning: the simplest kind of learning by trial and error. All it knows is written in one big table.

The table has a row for every situation (angle and speed, cut into boxes) and a column for every choice (push left, nothing, push right).
Each number answers: how much reward will I still get if I make this choice here?
"""
import numpy as np
from legs import FASTEST, STRONGEST, Legs

ANGLES, SPEEDS, CHOICES = 61, 61, np.array([-STRONGEST, 0, STRONGEST])
FUTURE = .98                                # reward later counts a little less than reward now


def box(angle, speed):
    """In which box of the table is this situation?"""
    a = ((angle + np.pi) / (2 * np.pi) * ANGLES).astype(int) % ANGLES
    s = np.clip((speed / FASTEST + 1) / 2 * SPEEDS, 0, SPEEDS - 1).astype(int)
    return a, s


def learn(rounds=40000, n=1000, seed=0, rate=.2):
    """1000 legs practise at the same time and share one table. Returns the table and the average reward along the way."""
    legs, rng = Legs(n, seed), np.random.default_rng(seed)
    table, curve, total = np.zeros((ANGLES, SPEEDS, 3)), [], 0
    for i in range(rounds):
        curious = max(.05, 1 - i / (rounds * .6))                       # at first mostly random choices, later mostly the best known one
        a, s = box(legs.angle, legs.speed)
        choice = np.where(rng.random(n) < curious, rng.integers(0, 3, n), table[a, s].argmax(1))
        reward = legs.move(CHOICES[choice])
        a2, s2 = box(legs.angle, legs.speed)
        better_guess = reward + FUTURE * table[a2, s2].max(1)           # what I got now + the best I can expect from here
        table[a, s, choice] += rate * (1 - .9 * i / rounds) * (better_guess - table[a, s, choice])      # move the old guess a bit towards the better guess
        legs.restart(np.where(rng.random(n) < 1 / legs.length)[0])
        total += reward.mean()
        if i % 500 == 499:
            curve.append(total / 500)
            total = 0
    return table, curve


def choose(table, angle, speed):
    a, s = box(angle, speed)
    return CHOICES[table[a, s].argmax(1)]
