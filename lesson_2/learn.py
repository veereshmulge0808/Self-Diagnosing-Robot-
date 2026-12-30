"""Your part of lesson 2: the arm works out how long its own parts are."""
import math
import random


def collect(arm, count):
    """Move to random positions and write down what happened. Returns a list with one row per position."""
    data = []
    for i in range(count):
        angle1 = random.uniform(0, 3.14)
        angle2 = random.uniform(-2, 2)
        x, y = arm.look(angle1, angle2)
        data.append([angle1, angle2, x, y])
        # STEP 1: write two lines here.
        #   a) let the arm look: it returns x and y of the hand
        #   b) add one row to data: angle1, angle2, x, y

    return data


def predict(part1, part2, angle1, angle2):
    """If the parts were this long (cm), where would the hand be? Returns x and y."""
    x = part1 * math.cos(angle1) + part2 * math.cos(angle1 + angle2)          # STEP 2a: how far right the hand is
    y = part1 * math.sin(angle1) + part2 * math.sin(angle1 + angle2)          # STEP 2b: how far up the hand is
    return x, y


def gap(part1, part2, data):
    """How wrong is this guess? The average distance (cm) between the predicted hand and the real hand."""
    total = 0.0
    for angle1, angle2, x, y in data:
        guess_x, guess_y = predict(part1, part2, angle1, angle2)
        total = total + math.dist((guess_x, guess_y), (x, y))     # STEP 2c: replace 0.0, the distance between (guess_x, guess_y) and (x, y)
    return total / len(data)


def slopes(part1, part2, data):
    """If a part were a tiny bit longer, how would the gap change? Returns one number for each part.

    Below zero: longer makes the gap smaller. Above zero: longer makes the gap bigger.
    """
    tiny = 0.01
    now = gap(part1, part2, data)
    slope1 = (gap(part1 + tiny, part2, data) - now) / tiny
    slope2 = (gap(part1, part2 + tiny, data) - now) / tiny       # STEP 3a: the same as the line above but for part 2
    return slope1, slope2


LEARNING_RATE = 1.0     # how big each correction is


def improve(part1, part2, data, rounds=60):
    """Correct the guess again and again. Returns a list of all the guesses, from the first to the last."""
    guesses = [(part1, part2)]
    for i in range(rounds):
        slope1, slope2 = slopes(part1, part2, data)
        # STEP 3b: write two lines here, one for part1 and one for part2.
        #   new length = old length - LEARNING_RATE * its slope
        part1 = part1 - LEARNING_RATE * slope1
        part2 = part2 - LEARNING_RATE * slope2

        guesses.append((part1, part2))
    return guesses


def split(data, count):
    """Cut the data in two: the first rows are for practice, all the rows after them are kept hidden for the exam."""
    practice = data[:count]     # STEP 4a: keep only the first `count` rows
    exam = data[count:]       # STEP 4a: keep only the rows after those

    return practice, exam


def remember(practice, angle1, angle2):
    """A learner that only memorises: it finds the practice row with the most similar angles and repeats its x and y."""
    nearest, smallest = None, 1000000
    for row in practice:
        how_far = math.dist((angle1, angle2), (row[0], row[1]))       # STEP 4b: replace 0.0, the distance between (angle1, angle2) and (row[0], row[1])
        if how_far < smallest:
            nearest, smallest = row, how_far
    return nearest[2], nearest[3]


def memory_gap(practice, data):
    """The same as gap, but for the learner that memorises. Nothing to change here."""
    total = 0.0
    for angle1, angle2, x, y in data:
        total = total + math.dist(remember(practice, angle1, angle2), (x, y))
    return total / len(data)


LIMIT = 2.0             # cm. A healthy arm has a gap of about 1 cm, because its eye is about 1 cm off


def is_hurt(part1, part2, data):
    """The arm believes its parts are this long. Does that still fit what it sees? True means something is wrong."""
    return gap(part1, part2, data) > LIMIT        # STEP 5a: is the gap bigger than LIMIT?


def diagnose(part1, part2, data):
    """Which part changed, and by how much (cm)? Below zero means it got shorter."""
    new1, new2 = improve(part1, part2, data)[-1]        # learn again, starting from the old lengths
    change1 = new1 - part1
    change2 = new2 - part2
    # STEP 5b: if part 2 changed more than part 1, return "part 2" and its change. abs() removes the minus sign
    if abs(change2) > abs(change1):
        return "part 2", change2
    return "part 1", change1
