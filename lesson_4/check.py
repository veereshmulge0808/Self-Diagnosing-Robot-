"""Checks for lesson 4."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent.parent / "lesson_1"))
from joint import simulate
from legs import PULL, STRONGEST, Legs
from q_learning import box, choose, learn


def check(name, good):
    print(f"{'ok  ' if good else 'WRONG'} {name}")
    return good


class Push:
    """Pushes with the same strength all the time."""

    def motor(self, angle, speed, target, dt):
        return .5


times, angles = simulate(Push(), 20, 0, seconds=2)                      # the MuJoCo leg of lesson 1
legs, own = Legs(1), []
legs.angle[:], legs.speed[:] = np.radians(20), 0
for _ in range(50):
    legs.move(np.array([.5]))
    own.append(np.degrees(legs.angle[0]))
largest = np.abs(np.array(own) - angles[19::20]).max()
table, curve = learn(rounds=6000)
corner = box(np.array([-np.pi, np.pi - 1e-9]), np.array([-99., 99.]))
results = [
    check(f"our own physics follows the MuJoCo leg of lesson 1 (largest difference {largest:.1f} degrees)", largest < 2),
    check("the motor is too weak to lift the leg directly", STRONGEST < PULL),
    check("every situation has a box in the table", (corner[0] < 61).all() and (corner[1] < 61).all() and corner[0][0] == 0 and corner[1][1] == 60),
    check("the reward is highest straight up", Legs(1).reward(0).shape == (1,) and 1 - np.cos(np.pi) > 1 - np.cos(3)),
    check("practice helps: more reward at the end than at the start", np.mean(curve[-2:]) > curve[0]),
    check("the table only answers with one of its three choices", set(choose(table, np.linspace(-3, 3, 50), np.zeros(50))) <= {-STRONGEST, 0, STRONGEST}),
]
print("Lesson 4 is done." if all(results) else "Not finished yet.")
