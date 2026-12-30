# 4. Lesson 3: a network that knows how it should move (deep learning)

**Folder:** `lesson_3`. **Question:** what if we have no formula?

In lesson 2 we knew the formula and only two numbers were missing. For movement with weight, speed and friction the formula is long, and for a walking robot nobody can write it down. A **neural network** learns the formula itself.

## The task
The same arm now has two motors. From what it feels now, it must predict **how its speeds change in the next 0.05 seconds**.

| Input (6 numbers) | Output (2 numbers) |
|---|---|
| sine and cosine of joint 2, speed 1, speed 2, push 1, push 2 | change of speed 1, change of speed 2 |

- **Why sine and cosine instead of the angle?** 359° and 1° are almost the same position but very different numbers. Sine and cosine do not have this jump.
- **Why not joint 1?** The arm lies flat, so it moves the same way whichever way joint 1 points. Leaving out useless inputs makes learning easier.
- **Why are the speeds divided by 5 and the pushes by their maximum?** Networks learn best when all inputs have about the same size.

## The network, by hand (`network.py`)
```python
self.hidden = np.tanh(x @ self.w1 + self.b1)
return self.hidden @ self.w2 + self.b2
```
1. `x @ w1` : every hidden number is a mix of all 6 inputs. The mixing amounts are the **weights**.
2. `+ b1` : an offset, called **bias**.
3. `tanh` bends the result into an S-shape between −1 and 1. **Without this bend**, two layers of mixing are the same as one, and the network could only learn straight lines. The bend is called an **activation function**. The robot uses another one, ELU.
4. `hidden @ w2 + b2` : the outputs are a mix of the 32 hidden numbers.

That gives 6×32 + 32 + 32×2 + 2 = 290 parameters.

## Backpropagation
In lesson 2 we found a slope by trying: change one number, measure again. With 290 numbers that means 290 extra measurements per step; with 80,000 it is hopeless. **Backpropagation** finds all slopes in one go, from the back to the front:

```python
wrong = 2 * (self.predict(x) - y) / y.size           # how wrong is each output?
w2, b2 = self.hidden.T @ wrong, wrong.sum(0)         # slopes of the last weights
back = (wrong @ self.w2.T) * (1 - self.hidden ** 2)  # pass the error back through the same weights
w1, b1 = self.x.T @ back, back.sum(0)                # slopes of the first weights
```
In words: a weight is to blame if its input was big **and** the output it feeds was wrong. `1 - hidden²` is the slope of tanh. This is the chain rule from maths class, used again and again.

`check.py` compares these slopes with the slow way of lesson 2. They agree to 5 decimals. That test is called a **gradient check**.

**Mini-batches:** we don't use all 6,000 examples for each step, only 32 at a time. The slope is a bit less exact, but we get about 190 steps per round instead of one. One pass through all examples is an **epoch** (a "round" in our code).

## The same in PyTorch (`with_torch.py`)
`gap.backward()` does the whole backpropagation for us, for any network. So we can use two hidden layers of 64. **Adam** is gradient descent that chooses its own step size for every weight.

![Results of the networks](../lesson_3/network.png)

| Who predicts | Error in the exam |
|---|---|
| Straight-line formula | 44.3% |
| Our network by hand | 26.7% |
| PyTorch network | 12.7% |
| Team of 5 networks | 11.4% |

(100% = always answering the average. The sensors are noisy, so 0% is impossible.)

## Surprise: noticing damage without knowing any damage
The network learned only from a **healthy** arm. So it always answers "how would a healthy arm move now?". Then:

> **surprise = the difference between what it expected and what really happened**

averaged over one second, because a single moment is too noisy.

![The arm notices the damage](../lesson_3/surprise.png)

| What happened | Me or world | Surprise (healthy = 1) | Moments above the alarm level |
|---|---|---|---|
| healthy | | 1.0 | 1% |
| motor 2 at 60% | me | 2.9 | 62% |
| motor 1 at 80% | me | 1.5 | 13% |
| stiff joint 2 | me | 3.1 | 71% |
| holding 0.2 kg | world | 1.5 | 5% |
| pulled by a rubber band | world | 2.2 | 39% |

- **Strength:** it never saw any of these problems and still notices most of them.
- **Weakness 1:** mild problems are hard to notice.
- **Weakness 2:** surprise says *that* something is wrong, not *what*. That is why the final robot has two networks: one for "strange" and one for "what".

## Knowing that you don't know
Five networks learn the same data but start with different random weights. Where they have seen many examples they agree. With pushes three times harder than in practice they disagree almost 4 times as much (0.0060 → 0.0220), and their real error is also bigger. **Disagreement is a warning: "I have never seen this."** A group like this is called an **ensemble**, and the final robot uses one of three.
