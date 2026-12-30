# 3. Lesson 2: an arm that measures itself (machine learning)

**Folder:** `lesson_2`. **Question:** can a machine find numbers that nobody told it?

## The setup
An arm with two parts lies on a table. Real lengths: 30 cm and 20 cm. The arm does not know them. It can move its joints and an "eye" tells it where its hand is, but the eye is about 1 cm off every time.

All of machine learning is in these four steps: **collect data, guess, measure the gap, correct the guess.**

## Step 1: collect data
`collect` moves the arm to 20 random positions and writes down one row for each: `angle1, angle2, x, y`. The angles are the **input**, the hand position is the **answer** (also called *label*). Learning from examples with answers is called **supervised learning**.

## Step 2: guess and measure the gap
```python
x = part1 * cos(angle1) + part2 * cos(angle1 + angle2)
y = part1 * sin(angle1) + part2 * sin(angle1 + angle2)
```
This formula says where the hand *would* be if the parts had these lengths. In robotics it is called **forward kinematics**. The second part points in the direction `angle1 + angle2` because the second joint sits on the first part and turns with it.

The formula with its unknown numbers is the **model**. The unknown numbers `part1` and `part2` are its **parameters**.

`gap` is the average distance between predicted hand and real hand. The common name is **loss**. Small gap = good guess.

| Guess | Gap |
|---|---|
| 10 and 10 cm | 26.0 cm |
| 40 and 10 cm | 8.9 cm |
| 25 and 25 cm | 4.3 cm |
| 30 and 20 cm (true) | 1.0 cm |

Even the true lengths have a gap of 1 cm. That is the error of the eye, and no learning can remove it. It is called **noise**.

## Step 3: correct the guess (gradient descent)
Try making part 1 a tiny bit longer (0.01 cm). Does the gap grow or shrink, and how fast? That is the **slope**:
```python
slope1 = (gap(part1 + tiny, part2, data) - now) / tiny
```
Then take a step *against* the slope:
```python
part1 = part1 - LEARNING_RATE * slope1
```
If longer makes the gap bigger (slope above 0), make it shorter, and the other way round. Do it 60 times.

![Going downhill](../lesson_2/downhill.png)

Think of walking downhill in fog: you can't see the valley, but you feel which way the ground slopes. The list of all slopes is called the **gradient**, so this is **gradient descent**. Starting at 10 and 10, the arm ends at 29.9 and 20.4 cm.

![The guess moves to the real lengths](../lesson_2/learning.png)

**Learning rate** is the size of each step. Too small: it takes forever. Too big: it jumps over the valley. With 2 it ends at a gap of 1.3 cm and with 5 at 3.2 cm, both worse than 1.0.

**This one line (`new = old - rate * slope`) is how every neural network in this project learns too.** Only the number of parameters changes: 2 here, about 80,000 for walking.

## Step 4: the exam (did it learn, or only memorise?)
We keep 20 rows hidden while it learns and test on them afterwards.

| Learner | Gap in practice | Gap in the exam |
|---|---|---|
| The formula | 1.0 cm | 1.1 cm |
| The memoriser (repeats the most similar row) | 0.0 cm | **14.8 cm** |

![The exam](../lesson_2/exam.png)

The memoriser is perfect on what it has seen and bad on everything else. That is **overfitting**. So a score on practice data means nothing. This is why every result in this project comes from robots, worlds and buildings that the networks never saw.

## Step 5: damage
The arm keeps the lengths it learned while healthy. After an accident it makes 10 test moves:
```python
return gap(part1, part2, data) > LIMIT          # is_hurt: does my idea of myself still fit?
```
LIMIT is 2 cm because a healthy arm always has a gap of about 1 cm. Then `diagnose` learns again, starting from the old lengths, and looks which one changed more. `abs()` removes the minus sign, because "6 cm shorter" is a change of −6.

| What really happened | Gap | Alarm | The arm says |
|---|---|---|---|
| nothing | 1.2 cm | no | |
| part 1 is 6 cm shorter | 6.5 cm | yes | part 1 changed by −6.6 cm |
| part 2 is 6 cm shorter | 6.8 cm | yes | part 2 changed by −6.8 cm |
| part 2 is 2 cm shorter | 2.8 cm | yes | part 2 changed by −2.7 cm |
| part 2 is 1 cm shorter | 1.6 cm | **no** | missed |

![Learning again after damage](../lesson_2/relearn.png)

The last row is important: **small damage hides inside the noise.** Lower the limit and you find it, but then healthy arms raise false alarms. Every alarm in the world has this trade-off, and it comes back in chapter 10.

This lesson is a small copy of the 2006 paper *Resilient Machines Through Continuous Self-Modeling*: a robot has an idea of its own body, notices when it no longer fits, and learns a new one.
