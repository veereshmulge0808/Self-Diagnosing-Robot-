# 5. Lesson 4: learning by trial and error (reinforcement learning)

**Folder:** `lesson_4`. **Question:** what if nobody can tell us the right answer?

In lessons 2 and 3 every example came with the right answer. For walking nobody can say "the right push for motor 7 at this moment is 0.31". We can only say afterwards: "that went well". Learning from such scores is **reinforcement learning (RL)**.

## The task
The leg of lesson 1, but the motor is too weak: lifting it sideways needs a push of 1.6 and the motor has 0.7. The goal is to stand **straight up**. The only way is to swing back and forth and collect speed, like a child on a swing. So it must first move *away* from the goal. PID can't do that.

## The words

| Word | Here |
|---|---|
| **State** | angle and speed of the leg |
| **Action** | how hard to push |
| **Reward** | 2 when it points straight up, 0 when it hangs down, minus a little for speed and effort |
| **Policy** | the rule "in this state, do that" (this is what we learn) |
| **Episode** | one try, 8 seconds |
| **Value** | how much reward will still come from here |

**Future reward counts a little less:** reward after n decisions is multiplied by 0.98ⁿ. This number is called **gamma** or discount. It makes the robot look ahead (about 50 decisions here), but not forever.

## Way 1: a table (Q-learning)
Cut angle and speed into 61 × 61 boxes. For each box and each of 3 choices (push left, nothing, push right), store one number **Q**: "how much reward will I still get if I do this here?". At first all are 0. After each move:

```python
better_guess = reward + FUTURE * table[a2, s2].max(1)
table[a, s, choice] += rate * (better_guess - table[a, s, choice])
```
In words: *what I just got, plus the best I can expect from where I am now, is a better guess than my old one. Move the old guess a bit towards it.* Good news travels backwards through the table: first the boxes near the top learn they are good, then the boxes that lead there, and so on. This is the **Bellman equation**.

**Explore or exploit?** If it always does what looks best, it never discovers anything. So at first it moves at random, and later it mostly takes the best known choice, with 5% random moves left (`curious` in the code).

## Way 2: networks (PPO)
A table can't work for the walking robot: it feels 42 numbers at every moment, and even 10 boxes for each would give 10⁴² boxes. So a network replaces the table.

PPO has **two** networks:
- the **actor** looks at the state and decides
- the **critic** guesses the value of the state

The loop: try things out with some random noise → see which actions went *better than the critic expected* (the **advantage**) → make those a bit more likely → repeat. Chapter 7 explains every line, because the same file `robot/ppo.py` later teaches the robot to walk.

## Results

![Standing up](../lesson_4/standing_up.png)

| | Stands up | Trembling |
|---|---|---|
| PID | 0% | |
| Table | 100% | 0.5° |
| Networks | 100% | 0.0° |

The right picture shows what the table learned. The dark band is the path of the swing that leads to the top. Hanging still in the middle is the worst place to be.

![How many tries](../lesson_4/learning.png)

The table needed about 20 million decisions, the networks about 0.5 million. The reason: when the table learns something about one box, the neighbour box learns nothing. A network learns for similar states at the same time. That is **generalisation**.

## What went wrong here
- **The table failed at first.** With 6 million decisions it never stood up, because too many boxes were visited too rarely. With 40 million it worked every time. With 91 × 91 boxes even 40 million were not enough.
- **A graph above the maximum.** The first PPO curve went above 2, although 2 is the most you can get. The learning was right, but the log also added the critic's guess about the future. **If a result is impossibly good, look for the mistake.** The same thing happened in the second experiment of the research, where a test scored 100%.
