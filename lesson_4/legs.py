"""The leg of lesson 1 with a motor that is too weak to lift it. The task: get it to point straight UP and keep it there.

Lifting it sideways needs a push of 1.6. This motor has only 0.7. So the leg has to swing back and forth to collect speed, like a child on a swing.
Many legs are simulated at the same time, so that learning goes fast.
"""
import numpy as np

LENGTH, WEIGHT, STICK, BRAKE, GRAVITY = .3, .5, .05, .02, 9.81
INERTIA = WEIGHT * LENGTH ** 2 + .4 * WEIGHT * .035 ** 2 + STICK * LENGTH ** 2 / 3      # how hard it is to turn the leg
PULL = (WEIGHT * LENGTH + STICK * LENGTH / 2) * GRAVITY                                 # how hard gravity turns it back
STRONGEST = .7
MOMENT, SMALL = .04, .002                   # one decision every 0.04 s; the physics uses steps of 0.002 s
FASTEST = 15.0


class Legs:
    """angle 0 = hanging down, 3.14 = straight up."""
    actions, length = 1, 200                # one try = 200 decisions = 8 seconds

    def __init__(self, n, seed=0):
        self.n, self.rng = n, np.random.default_rng(seed)
        self.angle, self.speed, self.clock = np.zeros(n), np.zeros(n), self.rng.integers(0, self.length, n)
        self.restart(np.arange(n))

    def restart(self, rows):
        self.angle[rows] = self.rng.uniform(-np.pi, np.pi, len(rows))
        self.speed[rows] = self.rng.uniform(-3, 3, len(rows))

    def move(self, push):
        push = np.clip(push, -STRONGEST, STRONGEST)
        for _ in range(round(MOMENT / SMALL)):
            self.speed += SMALL * (push - PULL * np.sin(self.angle) - BRAKE * self.speed) / INERTIA
            self.angle += SMALL * self.speed
        self.angle = (self.angle + np.pi) % (2 * np.pi) - np.pi
        self.speed = np.clip(self.speed, -FASTEST, FASTEST)
        return self.reward(push)

    def reward(self, push):
        """2 when it stands straight up, 0 when it hangs down, a little less for speed and for effort."""
        return 1 - np.cos(self.angle) - .005 * self.speed ** 2 - .05 * push ** 2

    # the next two are what ppo.py needs
    def look(self):
        see = np.stack([np.sin(self.angle), np.cos(self.angle), self.speed / 5], 1).astype(np.float32)
        return see, see

    def step(self, action):
        reward = self.move(STRONGEST * action[:, 0])
        self.clock += 1
        over = self.clock >= self.length
        self.restart(np.where(over)[0])
        self.clock[over] = 0
        return reward.astype(np.float32), over, over
