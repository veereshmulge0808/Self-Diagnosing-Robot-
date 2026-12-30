# 10. Feeling what is wrong (`feel.py`, `train_feel.py`, `exam_feel.py`)

The heart of the project. Two kinds of networks listen to the body all the time.

| | **Namer** | **Expecter** |
|---|---|---|
| Question | What is wrong? | Does this feel normal? |
| Learned from | healthy and broken robots, with the right answer | healthy moments only |
| Output | a percentage for each of the 35 answers | how the next moment should feel. The difference to reality is the **surprise** |
| Good at | naming known problems | noticing problems that nobody ever showed it |
| Idea from | lesson 2 (learning with answers) | lesson 3 (surprise) |

## Making examples
24,576 robots walk for 8 seconds. At a random moment something breaks (or nothing: 34%). They react in different ways: walk on, back up, or stand still. Everything they feel is written down, together with the truth. Nobody has to label anything by hand, because the simulator knows the answer. That is a big advantage of simulation.

Orders and rubble are like in a real mission: straight on, curves, slowly, turning on the spot, dense and loose rubble. **This was a mistake at first:** the first examples had no turning on the spot, so in the building it felt "strange" and raised false alarms. *Training must look like the real use.* The same happened again later with high rubble, so half of the examples now have blocks up to 8.5 cm high.

## The Namer: a network with a memory (GRU)
One moment does not show what is wrong. A weak motor shows itself over several steps. So the network needs a memory.

A **GRU** (gated recurrent unit) keeps 128 numbers of memory. At every moment two "gates", numbers between 0 and 1 that are learned too, decide:
- **reset gate:** how much of the old memory is useful for the new thought?
- **update gate:** how much of the memory is replaced by the new thought?

So it can hold on to something important ("the front left foot did not follow two seconds ago") and forget the rest.

**Softmax** turns the 35 outputs into percentages that add up to 100%. The loss is **cross-entropy**: it punishes a small percentage on the right answer, and it punishes *very* hard if the network was sure and wrong.

**In half of the examples it starts to listen in the middle of the walk**, because that also happens in a mission. The first 0.3 seconds after something breaks do not count, because nobody can know it that quickly.

## Three Namers instead of one
Three networks with different random starts vote; we use the average percentage. Where they disagree, the average is less sure. That is the ensemble of lesson 3.

## Honest percentages (`calm`)
Networks are often too sure or not sure enough. After training, all outputs are divided by one number, chosen on fresh robots so that the percentages fit reality. This is called **temperature scaling**. Then "85% sure" can be taken seriously:

![Is the percentage honest?](honest.png)

The line should lie on the dashed one. Ours lies a little above it: when it says 78%, it is right in 85% of the cases. So the robot is **a little too modest**. That is the better side to be wrong on.

## The Expecter
Input: the last three moments and the order. Output: the next moment. It learns only from healthy robots. For each sensor we know how large its error normally is, so a surprise of 1 means "normal" and 3 means "three times more than normal" (squared errors, averaged over about 0.7 seconds).

## Results
From the final exam: 250 new robots for each kind of problem, in worlds that no network has seen. The question: **fine, me, or the world?**

| 4 s after something broke, still walking | Our networks | Simple method |
|---|---|---|
| Nothing is wrong | 98% | 100% |
| Weak motor | 92% | 48% |
| Dead motor | 100% | 94% |
| Lower leg missing | 100% | 100% |
| Foot caught | 100% | 97% |
| Slippery floor | 94% | 11% |
| Path blocked | 100% | 81% |
| **Fair score** (fine, me and the world count the same) | **98%** | **81%** |
| *Secret:* jammed joint | 97% | 97% |
| *Secret:* cable | 100% | 97% |

For the known problems, the exact name (which of 12 motors, which leg) is right in 91 to 100% of the cases.

**The simple method** (`simple.py`) is what an engineer would try first: averages over the last second (how far is every joint from its order, how fast does it move, how much does the body tilt) and then a **logistic regression**, a linear rule. It is trained on examples that look exactly like the exam, so it even has an advantage.

**What this shows:** for a dead motor or a missing leg nobody needs a neural network. For small and hidden problems you do: a weak motor and a slippery floor show themselves only in *how* the movement goes on over several steps, and an average hides that. When the robot backs up, the simple method falls to 62%, ours stays at 97%. And the simple method is just as good on the two secret problems, as long as the robot walks forward: both are large and easy to feel.

## Is it too good? The placebo test
In the December research a score of 100% turned out to be a mistake. So we tested this one as well: robots get the *label* "broken", but nothing really happens to them. A network that gets the answer through some leak would still find it.

**Result:** it answers "nothing is wrong" in **98%** of the fake cases and names the fake problem in **0%**. So there is no leak: it really feels the damage.

## How mild can a problem be?
![How weak must a motor be?](weak_motor.png)

In practice it only met motors with 20 to 50% of their strength (grey area). With 40% left, it notices 90% of the weak motors. With half of the strength it is 72%, with 60% left only 38%, and from 80% on almost nothing.

That is a sensible limit: every healthy robot here has motors that differ by up to 15%. A motor with 90% strength is **not broken**, it is normal. A robot that complains about it would raise false alarms all day.
