"""Lesson 4: a leg with a weak motor learns to stand upside down, first with a table (Q-learning), then with networks (PPO)."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE.parent / "robot"))                          # the same ppo.py that later teaches the robot to walk
from legs import STRONGEST, Legs
from ppo import DEVICE, train
from q_learning import ANGLES, FASTEST, choose, learn

plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ebebeb", "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00a383", "#8a8a92"


def exam(decide, n=500, moments=250):
    """500 legs that all start hanging down. Returns their angles (degrees away from straight up) and the reward."""
    legs = Legs(n, seed=99)
    legs.angle, legs.speed = legs.rng.uniform(-.3, .3, n), legs.rng.uniform(-.5, .5, n)
    away, reward = [], []
    for _ in range(moments):
        reward.append(legs.move(decide(legs)))
        away.append(np.degrees(np.pi - np.abs(legs.angle)))
    away = np.array(away)
    return away, np.mean(reward), np.mean((away[-50:] < 15).all(0)), np.abs(np.diff(away[-50:], axis=0)).mean()


class Pid:
    """The controller of lesson 1, for many legs at once."""

    def __init__(self):
        self.total = 0

    def __call__(self, legs):
        error = (np.pi - legs.angle + np.pi) % (2 * np.pi) - np.pi
        self.total = self.total + error * .04
        return 5 * error - .3 * legs.speed + 5 * self.total


print("learning with a table ...", flush=True)
table, curve = learn()
print("learning with networks ...", flush=True)
actor, critic, history = train(Legs(512, seed=1), 200, horizon=32, gamma=.98, hidden=(64, 64), entropy=.002)


def network(legs):
    with torch.no_grad():
        return STRONGEST * actor(torch.tensor(legs.look()[0], device=DEVICE)).cpu().numpy()[:, 0]


results = {"PID (lesson 1)": exam(Pid()), "table (Q-learning)": exam(lambda legs: choose(table, legs.angle, legs.speed)), "networks (PPO)": exam(network)}
print(f"\n{'':22s}{'stands up in the last 2 s':>28s}{'average reward':>18s}{'trembling':>14s}")
for name, (away, reward, stands, tremble) in results.items():
    print(f"{name:22s}{stands:28.0%}{reward:18.2f}{tremble:12.1f}°")

figure, (left, right) = plt.subplots(1, 2, figsize=(14, 5.2), layout="constrained", width_ratios=(1.25, 1))
time = np.arange(250) * .04
for (name, (away, *_)), color in zip(results.items(), (GREY, ORANGE, BLUE)):
    left.plot(time, away[:, 0], color=color, lw=2, label=name)
left.set(title="From hanging down (180°) to straight up (0°)", xlabel="time (seconds)", ylabel="degrees away from straight up", ylim=(-5, 185))
left.legend(frameon=False, loc="upper right")
value = table.max(2)
picture = right.imshow(value.T, origin="lower", aspect="auto", extent=(-180, 180, -FASTEST, FASTEST), cmap="Blues")
right.set(title="How good is each situation? (the table)", xlabel="angle (degrees, 0 = hanging down, 180 = up)", ylabel="speed (radians per second)")
right.grid(visible=False)
figure.colorbar(picture, ax=right, label="expected future reward")
figure.savefig(HERE / "standing_up.png", dpi=100)

figure, axes = plt.subplots(figsize=(11, 4.6), layout="constrained")
for name, tried, reward, color in (("table (Q-learning)", [(i + 1) * 500 * 1000 for i in range(len(curve))], curve, ORANGE),
                                   ("networks (PPO)", [(h["round"] + 1) * 512 * 32 for h in history], [h["reward"] for h in history], BLUE)):
    axes.semilogx(tried, reward, color=color, lw=2, label=name)
axes.set(title="The networks need far fewer tries than the table", xlabel="decisions tried (each line further right = 10 times more)", ylabel="average reward (2 is the most)", ylim=(0, 2))
axes.legend(frameon=False, loc="upper left")
figure.savefig(HERE / "learning.png", dpi=100)
print("\ngraphs saved: standing_up.png, learning.png")
