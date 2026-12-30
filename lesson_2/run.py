"""Step 1: collect the data, print it and draw it. Step 2: measure how wrong some guesses are.
Step 3: let the arm correct its own guess. Step 4: test it on positions it has never seen.
Step 5: damage the arm and let it find out what is wrong.

Add --watch to see the arm move in a 3D window."""
import argparse
import random
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from arm import Arm
from learn import collect, diagnose, gap, improve, is_hurt, memory_gap, predict, remember, split

options = argparse.ArgumentParser()
options.add_argument("--watch", action="store_true")
options = options.parse_args()

random.seed(1)                      # the same "random" positions every time, so results can be compared
arm = Arm(watch=options.watch)
data = collect(arm, 20)
arm.close()

print(f"{len(data)} positions collected")
if data:
    print("  angle 1   angle 2   hand x   hand y")
    for angle1, angle2, x, y in data[:5]:
        print(f"{angle1:9.2f}{angle2:10.2f}{x:9.1f}{y:9.1f}")
    print("  ...")
    hands = np.array(data)[:, 2:]
    plt.figure(figsize=(7.5, 5.6))
    plt.scatter(hands[:, 0], hands[:, 1], s=70, color="#257de0", edgecolor="white", linewidth=1.5, zorder=3)
    plt.plot(0, 0, "s", ms=12, color="#4d4d55")
    plt.annotate("shoulder (never moves)", (0, 0), (0, -5.5), ha="center", color="#666666")
    plt.title("Where the hand was seen, 20 positions", loc="left", fontweight="bold")
    plt.xlabel("x (cm)")
    plt.ylabel("y (cm)")
    plt.axis("equal")
    plt.grid(color="#ebebeb")
    plt.gca().set_axisbelow(True)
    plt.gca().spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    plt.savefig(Path(__file__).with_name("data.png"), dpi=110)
    print("graph saved: data.png")

if data and predict(1, 1, 0, 0) != (0, 0):
    print("\nStep 2: how wrong is each guess?")
    print("  part 1   part 2   average gap")
    for part1, part2 in ((10, 10), (40, 10), (25, 25), (30, 20)):
        print(f"{part1:8d}{part2:9d}{gap(part1, part2, data):11.1f} cm")
    figure, both = plt.subplots(1, 2, figsize=(13, 5.8), sharex=True, sharey=True)
    for axes, (part1, part2) in zip(both, ((10, 10), (30, 20))):
        guesses = np.array([predict(part1, part2, row[0], row[1]) for row in data])
        for guess, hand in zip(guesses, hands):
            axes.plot([guess[0], hand[0]], [guess[1], hand[1]], color="#bbbbbb", lw=1.5, zorder=1)
        axes.scatter(hands[:, 0], hands[:, 1], s=90, color="#257de0", edgecolor="white", linewidth=1.5, zorder=2, label="real hand")
        axes.scatter(guesses[:, 0], guesses[:, 1], s=45, color="#f47230", edgecolor="white", linewidth=1.2, zorder=3, label="predicted hand")
        axes.set_title(f"Guess: {part1} cm and {part2} cm. Average gap {gap(part1, part2, data):.1f} cm", loc="left", fontweight="bold")
        axes.set_xlabel("x (cm)")
        axes.set_aspect("equal")
        axes.grid(color="#ebebeb")
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
    both[0].set_ylabel("y (cm)")
    both[0].legend(loc="lower left", frameon=False)
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("gap.png"), dpi=100)
    print("graph saved: gap.png")

guesses = improve(10, 10, data) if data else [(10, 10)]
if guesses[-1][0] != 10 and guesses[-1][1] != 10:
    print("\nStep 3: the arm corrects its own guess")
    print("  correction   part 1   part 2   average gap")
    for i in (0, 1, 2, 5, 10, 20, 30, 60):
        print(f"{i:12d}{guesses[i][0]:9.1f}{guesses[i][1]:9.1f}{gap(*guesses[i], data):11.1f} cm")
    figure, (left, right) = plt.subplots(1, 2, figsize=(13, 5))
    left.plot([gap(*guess, data) for guess in guesses], color="#4d4d55", lw=2)
    left.set_title("The gap shrinks", loc="left", fontweight="bold")
    left.set_ylabel("average gap (cm)")
    for part, (name, color, real) in enumerate((("part 1", "#257de0", 30), ("part 2", "#f47230", 20))):
        lengths = [guess[part] for guess in guesses]
        right.axhline(real, color="#999999", lw=1.2, ls=(0, (4, 3)), zorder=1)
        right.plot(lengths, color=color, lw=2, label=name, zorder=2)
        right.annotate(f"{name}: {lengths[-1]:.1f} cm", (60, lengths[-1]), (0, 8), textcoords="offset points", ha="right", color="#333333")
    right.set_title("The guesses move to the real lengths (dashed)", loc="left", fontweight="bold")
    right.set_ylim(top=36)
    right.set_ylabel("guessed length (cm)")
    right.legend(loc="lower right", frameon=False)
    for axes in (left, right):
        axes.set_xlabel("correction")
        axes.set_ylim(bottom=0)
        axes.grid(color="#ebebeb")
        axes.set_axisbelow(True)
        axes.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(Path(__file__).with_name("learning.png"), dpi=100)
    print("graph saved: learning.png")

practice, exam = split(data + collect(Arm(seed=1), 20), 20)     # the same 20 positions as before, and 20 new ones
if len(practice) == 20 and len(exam) == 20:
    lengths = improve(10, 10, practice)[-1]                     # learns from the practice rows only
    print("\nStep 4: the exam")
    print("                    practice gap   exam gap")
    print(f"the arm's formula {gap(*lengths, practice):11.1f} cm{gap(*lengths, exam):8.1f} cm")
    if memory_gap(practice, practice) == 0:
        print(f"the memoriser     {memory_gap(practice, practice):11.1f} cm{memory_gap(practice, exam):8.1f} cm")
        real = np.array(exam)[:, 2:]
        learners = (("The arm's formula", gap(*lengths, exam), [predict(*lengths, row[0], row[1]) for row in exam]),
                    ("The memoriser", memory_gap(practice, exam), [remember(practice, row[0], row[1]) for row in exam]))
        figure, both = plt.subplots(1, 2, figsize=(13, 6), sharex=True, sharey=True)
        for axes, (name, wrong, answers) in zip(both, learners):
            for answer, hand in zip(answers, real):
                axes.plot([answer[0], hand[0]], [answer[1], hand[1]], color="#bbbbbb", lw=1.5, zorder=1)
            axes.scatter(real[:, 0], real[:, 1], s=90, color="#257de0", edgecolor="white", linewidth=1.5, zorder=2, label="real hand")
            axes.scatter(*np.array(answers).T, s=45, color="#f47230", edgecolor="white", linewidth=1.2, zorder=3, label="answer")
            axes.set_title(f"{name}. Exam gap {wrong:.1f} cm", loc="left", fontweight="bold")
            axes.set_xlabel("x (cm)")
            axes.set_aspect("equal")
            axes.grid(color="#ebebeb")
            axes.set_axisbelow(True)
            axes.spines[["top", "right"]].set_visible(False)
        both[0].set_ylabel("y (cm)")
        both[0].legend(loc="lower center", frameon=False)
        figure.tight_layout()
        figure.savefig(Path(__file__).with_name("exam.png"), dpi=100)
        print("graph saved: exam.png")

believed = guesses[-1]                                          # the lengths it learned while it was healthy
cases = [(name, collect(Arm(part1, part2, seed=2), 10)) for name, part1, part2 in (
    ("nothing", 30, 20), ("part 1 is 6 cm shorter", 24, 20), ("part 2 is 6 cm shorter", 30, 14),
    ("part 2 is 2 cm shorter", 30, 18), ("part 2 is 1 cm shorter", 30, 19))]
broken = cases[2][1]
if is_hurt(*believed, broken):
    can_name = diagnose(*believed, broken)[0] == "part 2"       # step 5b is written
    print("\nStep 5: find the damage, with 10 test moves each time")
    print("  what really happened        gap   alarm   the arm says")
    for name, moves in cases:
        alarm, answer = is_hurt(*believed, moves), ""
        if alarm and can_name:
            part, change = diagnose(*believed, moves)
            answer = f"{part} changed by {change:.1f} cm"
        print(f"  {name:24s}{gap(*believed, moves):4.1f} cm   {'YES' if alarm else 'no ':5s}   {answer}")
    if can_name:
        again = improve(*believed, broken)[-1]
        real = np.array(broken)[:, 2:]
        figure, both = plt.subplots(1, 2, figsize=(13, 6.2), sharex=True, sharey=True, layout="constrained")
        for axes, name, lengths in zip(both, ("Old lengths", "Learned again"), (believed, again)):
            answers = np.array([predict(*lengths, row[0], row[1]) for row in broken])
            for answer, hand in zip(answers, real):
                axes.plot([answer[0], hand[0]], [answer[1], hand[1]], color="#bbbbbb", lw=1.5, zorder=1)
            axes.scatter(real[:, 0], real[:, 1], s=90, color="#257de0", edgecolor="white", linewidth=1.5, zorder=2, label="real hand")
            axes.scatter(answers[:, 0], answers[:, 1], s=45, color="#f47230", edgecolor="white", linewidth=1.2, zorder=3, label="predicted hand")
            axes.set_title(f"{name}: {lengths[0]:.1f} and {lengths[1]:.1f} cm. Gap {gap(*lengths, broken):.1f} cm", loc="left", fontweight="bold")
            axes.set_xlabel("x (cm)")
            axes.set_aspect("equal")
            axes.grid(color="#ebebeb")
            axes.set_axisbelow(True)
            axes.spines[["top", "right"]].set_visible(False)
        both[0].set_ylabel("y (cm)")
        both[0].legend(loc="lower center", frameon=False)
        figure.suptitle("Part 2 really is 14 cm now (it was 20)", x=.01, ha="left", color="#555555")
        figure.savefig(Path(__file__).with_name("relearn.png"), dpi=100)
        print("graph saved: relearn.png")
