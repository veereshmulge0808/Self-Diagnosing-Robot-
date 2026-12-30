"""Checks for lesson 2. Run it after you change learn.py."""
import math
import random
from learn import LEARNING_RATE, collect, diagnose, gap, improve, is_hurt, memory_gap, predict, remember, slopes, split


def check(name, good, hint):
    print(f"{'ok  ' if good else 'NOT YET'} {name}" + ("" if good else f"\n        hint: {hint}"))
    return good


class TestArm:
    """Not a real arm: it returns 1, 2 the first time, 3, 4 the second time, and so on, and remembers what it was asked."""

    def __init__(self):
        self.asked = []

    def look(self, angle1, angle2):
        self.asked.append((angle1, angle2))
        n = len(self.asked)
        return 2 * n - 1, 2 * n


print("Step 1: collect the data")
arm = TestArm()
data = collect(arm, 20)
rows = [list(row) if isinstance(row, (list, tuple)) else [] for row in data]
results = [
    check("the arm looked 20 times", len(arm.asked) == 20, "call arm.look(angle1, angle2) once in every round of the loop"),
    check("there are 20 rows", len(data) == 20, "add one row per round with data.append([...]), inside the loop"),
    check("every row has 4 numbers", bool(rows) and all(len(r) == 4 for r in rows), "one row is [angle1, angle2, x, y]"),
    check("each row holds the angles and what was seen there", rows == [[a, b, 2 * n + 1, 2 * n + 2] for n, (a, b) in enumerate(arm.asked)] and bool(rows), "the order is angle1, angle2, x, y"),
]
print("Step 1 is done." if all(results) else "Not finished yet.")


def near(a, b):
    return all(abs(p - q) < 1e-6 for p, q in zip(a, b))


print("\nStep 2: guess and measure the gap")
right_x, right_y = 30 * math.cos(0.5) + 20 * math.cos(1.2), 30 * math.sin(0.5) + 20 * math.sin(1.2)
example = [[0, 0, 23, 4], [0, 0, 20, 6]]            # with parts 10 and 10 the hand is at 20, 0: gaps 5 and 6
guess = [
    check("arm straight to the right: the hand is at 50, 0", near(predict(30, 20, 0, 0), (50, 0)), "x needs both parts: part1 * math.cos(...) + part2 * math.cos(...)"),
    check("arm straight up: the hand is at 0, 50", near(predict(30, 20, math.pi / 2, 0), (0, 50)), "y is the same as x, but with math.sin"),
    check("bent arm: the hand is in the right place", near(predict(30, 20, 0.5, 0.7), (right_x, right_y)), "part 2 points in the direction angle1 + angle2"),
    check("the gap is the average distance", near([gap(10, 10, example)], [5.5]), "math.dist((guess_x, guess_y), (x, y)) is the distance between two points"),
]
print("Step 2 is done." if all(results + guess) else "Not finished yet.")


def slope_by_hand(part1, part2, longer1, longer2, data):
    return (gap(part1 + longer1, part2 + longer2, data) - gap(part1, part2, data)) / 0.01


print("\nStep 3: correct the guess")
chance = random.Random(0)
seen = []                                           # 20 positions of an arm with parts 30 and 20, seen about 1 cm off
for i in range(20):
    a, b = chance.uniform(0, 3.14), chance.uniform(-2, 2)
    seen.append([a, b, 30 * math.cos(a) + 20 * math.cos(a + b) + chance.gauss(0, 1), 30 * math.sin(a) + 20 * math.sin(a + b) + chance.gauss(0, 1)])
by_hand = slope_by_hand(10, 10, 0.01, 0, seen), slope_by_hand(10, 10, 0, 0.01, seen)
one = improve(10, 10, seen, rounds=1)[-1]
step1, step2 = slopes(10, 10, seen)
last = improve(10, 10, seen)[-1]
correct = [
    check("the slope of part 1 is right", near(slopes(10, 10, seen)[:1], by_hand[:1]), "this line was already written: (gap(part1 + tiny, part2, data) - now) / tiny"),
    check("the slope of part 2 is right", near(slopes(10, 10, seen)[1:], by_hand[1:]), "make part 2 a tiny bit longer and leave part 1 as it is"),
    check("one correction changes both parts the right way", one != (10, 10) and near(one, (10 - LEARNING_RATE * step1, 10 - LEARNING_RATE * step2)), "part1 = part1 - LEARNING_RATE * slope1, and the same for part2. Both go inside the loop, before guesses.append"),
    check("starting at 10 and 10, it finds 30 and 20 (within 1 cm)", abs(last[0] - 30) < 1 and abs(last[1] - 20) < 1, f"it ended at {last[0]:.1f} and {last[1]:.1f}. If the checks above are ok, set LEARNING_RATE back to 1.0"),
]
print("Step 3 is done." if all(results + guess + correct) else "Not finished yet.")


print("\nStep 4: the exam")
rows = [[n, n, n, n] for n in range(10)]
practice, exam = split(rows, 7)
far_apart = [[0, 0, 11, 12], [1, 1, 21, 22], [3, 0, 31, 32]]
final = [
    check("practice is the first rows", practice == rows[:7], "a list can be cut with [ : ]. The first 3 rows of a list are data[:3]"),
    check("the exam is all the other rows", exam == rows[7:], "all the rows after the first 3 are data[3:]"),
    check("the memoriser finds the most similar angles", remember(far_apart, 0.9, 0.8) == (21, 22) and remember(far_apart, 2.5, 0.1) == (31, 32), "use math.dist, as in step 2c, but between two pairs of angles"),
    check("the memoriser makes no mistakes on its own practice rows", memory_gap(seen, seen) == 0, "the most similar row to a practice row is that row itself"),
]
print("Step 4 is done." if all(results + guess + correct + final) else "Not finished yet.")


def says(answer, name, change):
    return answer[0] == name and abs(answer[1] - change) < 1


print("\nStep 5: find the damage")                    # `seen` comes from an arm with parts 30 and 20
damage = [
    check("no alarm when the lengths still fit", is_hurt(30, 20, seen) == False, "return gap(...) > LIMIT gives True or False"),
    check("alarm when part 2 is 6 cm shorter than the arm believes", is_hurt(30, 26, seen) == True, "return gap(part1, part2, data) > LIMIT"),
    check("it names part 1 when part 1 got shorter", says(diagnose(36, 20, seen), "part 1", -6), "the last line of diagnose, return \"part 1\", change1, must stay as it was"),
    check("it names part 2 when part 2 got shorter", says(diagnose(30, 26, seen), "part 2", -6), "a part that got shorter has a change below zero. Compare the sizes without the minus sign: abs(change2) > abs(change1)"),
    check("it also works when part 2 got longer", says(diagnose(30, 14, seen), "part 2", 6), "use abs() around both changes"),
]
print("Step 5 is done. That was the last step of lesson 2!" if all(results + guess + correct + final + damage) else "Not finished yet.")
