"""Lesson 3: a network learns how the arm moves, and notices when the arm suddenly moves differently."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from arm import PROBLEMS, collect
from network import Network, straight_line
from with_torch import predict, team

torch.set_num_threads(2)
HERE = Path(__file__).parent
plt.rcParams.update({"font.size": 12, "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#ebebeb", "axes.axisbelow": True, "axes.titleweight": "bold", "axes.titlelocation": "left"})
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#4d4d55"

print("Step 1: the arm moves at random and writes down what happened")
x, y = collect(6000, seed=1)
x_exam, y_exam = collect(2000, seed=2)
print(f"  practice {len(x)} moments, exam {len(x_exam)} moments")

error = lambda answer, truth: np.sqrt(np.mean((answer - truth) ** 2)) / np.sqrt(np.mean((truth - truth.mean(0)) ** 2))
print("\nStep 2 and 3: who predicts the next moment best? (0% = perfect, 100% = always answering the average)")
line = straight_line(x, y)
small = Network()
gaps = small.learn(x, y, rounds=300)
nets = team(x, y)
answers = {"straight line": line(x_exam), "network by hand (32)": small.predict(x_exam), "PyTorch (64 + 64)": predict(nets[0], x_exam),
           "team of 5 PyTorch": np.mean([predict(n, x_exam) for n in nets], 0)}
for name, answer in answers.items():
    print(f"  {name:22s} error in the exam {error(answer, y_exam):6.1%}")

figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
left.semilogy(np.arange(1, len(gaps) + 1), gaps, color=GREY, lw=2)
left.set(title="The hand-written network learns", xlabel="round (one round = all 6,000 examples)", ylabel="gap (squared error, log scale)")
names = list(answers)
values = [error(answers[n], y_exam) * 100 for n in names]
right.barh(names[::-1], values[::-1], color=[BLUE, BLUE, BLUE, "#b8b8bd"], height=.6)
for i, v in enumerate(values[::-1]):
    right.annotate(f"{v:.1f}%", (v, i), (6, 0), textcoords="offset points", va="center")
right.set(title="Error on movements it never saw", xlabel="error (%)")
right.grid(axis="y", visible=False)
figure.savefig(HERE / "network.png", dpi=100)

print("\nStep 4: surprise = how far reality is from the prediction, averaged over the last 1 second (20 moments)")


def surprise(x, y):
    wrong = np.abs(np.mean([predict(n, x) for n in nets], 0) - y).sum(1)
    return np.convolve(wrong, np.ones(20) / 20, "valid")


quiet = surprise(*collect(4000, seed=3))
alarm = np.quantile(quiet, .999)
print(f"  alarm level: {alarm:.4f} (a healthy arm stays below it 99.9% of the time)")
print(f"  {'what happened':28s}{'me or world':>12s}{'surprise, healthy = 1':>24s}{'moments above the alarm level':>32s}")
found = {}
for i, (problem, side) in enumerate(PROBLEMS.items()):
    felt = surprise(*collect(2000, problem, seed=10 + i))
    found[problem] = felt.mean() / quiet.mean()
    print(f"  {problem:28s}{side:>12s}{found[problem]:24.1f}{np.mean(felt > alarm):32.0%}")

figure, axes = plt.subplots(figsize=(13, 4.6), layout="constrained")
a, b = collect(300, seed=20), collect(300, "motor 2 at 60%", seed=20)
felt = surprise(np.vstack([a[0], b[0]]), np.vstack([a[1], b[1]]))
seconds = (np.arange(len(felt)) + 19) * .05
axes.plot(seconds, felt, color=BLUE, lw=2)
axes.axhline(alarm, color=GREY, lw=1.3, ls=(0, (5, 4)))
axes.text(.2, alarm * 1.06, "alarm level", color=GREY)
axes.axvline(15, color=ORANGE, lw=2)
axes.text(15.2, felt.max() * 1.27, "motor 2 drops to 60%.\nNobody tells the arm.", color=ORANGE, va="top")
late = np.argmax((felt > alarm) & (seconds > 15))
axes.set(title=f"The arm notices the damage {seconds[late] - 15:.2f} seconds later", xlabel="time (seconds)", ylabel="surprise", ylim=(0, felt.max() * 1.3))
figure.savefig(HERE / "surprise.png", dpi=100)

print("\nStep 5: do the five networks agree? Disagreement means: I have never seen this")
for name, harder in (("same kind of pushes as in practice", 1.0), ("pushes twice as hard", 2.0), ("pushes three times as hard", 3.0)):
    new, truth = collect(1000, seed=30, harder=harder)
    each = np.array([predict(n, new) for n in nets])
    print(f"  {name:36s} disagreement {each.std(0).mean():.4f}   real error {np.abs(each.mean(0) - truth).mean():.4f}")
print("\ngraphs saved: network.png, surprise.png")
