# 8. Learning to walk (`practice.py` class `Walking`, `train_walk.py`)

Nobody programs the steps. We decide three things: **what the network sees, what gives reward, and how it practises.** The rest is trial and error with `ppo.py`.

## What goes in and out
| In (145 numbers) | |
|---|---|
| 3 × 42 | the last three moments of feelings |
| 3 | the **order**: forward speed, sideways speed, turning speed |
| 16 | the **belief**: what the robot thinks is broken (12 motors, 4 lower legs). 0 = fine, 0.6 = weak, 1 = dead or missing |

Out come 12 numbers. `standing pose + 0.4 × number` is the target angle of each motor.

**The belief is a bridge from the diagnosis to the walk.** The feeling networks fill it in, and the walking network can use it. Whether it really helps is one of the questions at the end of this chapter.

## The reward
Every 0.02 seconds the robot gets one number, the sum of these parts:

| Part | Why |
|---|---|
| + up to 1.5 for the ordered speed | the main goal |
| + up to 1.25 for the ordered turning | the main goal |
| − for every bit of distance from the order | so that "a little better" pays even when it is still far off |
| + for steps longer than 0.2 s, − for shorter ones | otherwise it trembles on the spot 9 times per second |
| − for a healthy foot that never lifts | otherwise it drags one foot |
| − for feet that slide | saves the feet, looks natural |
| − for bouncing and rolling | calm trunk |
| − for tilting | upright |
| − for sudden changes between decisions | smooth movements, kinder to motors |
| − for strong pushes | saves energy |
| − for joints far from the standing pose | no strange postures |
| − 3 for falling | |

The numbers (weights) are chosen by people and changed after looking at the result. This is called **reward design**, and it is half of the work in RL.

The main goal is scored with `exp(-error² / width)`: exactly right gives 1, far off gives 0, with a smooth hill in between.

## How it practises
- 1,536 robots at the same time, each in its own world (chapter 6).
- A try lasts 12 seconds. About every 4 seconds comes a new order.
- About every 5 seconds somebody bumps into the robot (a sudden change of speed).
- 30% stay healthy. The others get a damage, half of them right away and half in the middle of the walk.
- Up to 2 seconds later the robot is **told** what is broken. In 15% of the cases it never is, because in a real mission it does not know at first either.
- **It practises most what it does worst.** For every damage the program remembers how well it goes (`skill`) and picks the bad ones more often. This is an **automatic curriculum**.
- **Left and right are mirror images.** Every experience is also learned mirrored (`mirrors()`): swap the left and right legs, flip sideways angles, sideways speed and turning. This gives twice the experience for free and the same skill on both sides.

## What went wrong, and what fixed it
| Problem | Cause | Fix |
|---|---|---|
| One foot was dragged, 9 tiny steps per second | nothing in the reward forbade it | reward for long steps, minus for sliding and for a foot that never lifts |
| After changing the joint limits, robots fell all the time | the network had learned to lean on the old limits | train again. **A network fits only the body it was trained with** |
| Damage on the back right: 0 of 6 got home. The same damage on the back left: 6 of 6 | it learned each side separately and was unlucky on one | mirroring |
| Damaged robots stood still when they should turn (36% of the ordered turn) | turning clumsily cost more reward than not turning at all, so standing still paid | a higher reward for turning, and more practice of weak spots |

The last one is typical for RL: **the robot always does what you reward, not what you mean.**

## Results
Every kind of walker was trained three times from zero (1,800 rounds, about 24 minutes each). The best run of each kind practised 1,000 rounds more. The test: 17 bodies (healthy and 16 damages), 7 orders (forward, backward, turning, bows), new robots. **100% means that the robot moves exactly as ordered.**

| Walker | Healthy | Average with damage | Worst damage |
|---|---|---|---|
| Told what is broken, three runs | 65, 91, 95% | 54, 55, 78% | 44, 35, 56% |
| Told, best run + more practice | 98% | 94% | 88% |
| Never told, three runs | 85, 98, 99% | 56, 72, 92% | 42, 49, 68% |
| Never told, best run + more practice | 98% | **95%** | 91% |
| **Told, continued from the best "never told" run** | 98% | **96%** | 90% |
| Only ever healthy, three runs | 98, 99, 100% | 30, 33, 32% | 0 to 2% |

**A second test:** walk forward for 20 seconds at 0.4 m/s. After one second something breaks. 8 m would be perfect. The percentage says how many robots never fell.

| Walker | Healthy | Weak motor | Dead motor | Lower leg missing |
|---|---|---|---|---|
| Ours (told) | 7.9 m (100%) | 7.7 m (100%) | 7.9 m (99%) | 8.1 m (100%) |
| Ours, but we keep the damage secret from it | 7.9 m (100%) | 7.7 m (100%) | 7.9 m (99%) | 7.8 m (100%) |
| Never told | 7.9 m (100%) | 7.7 m (100%) | 7.9 m (99%) | 8.0 m (100%) |
| Only ever healthy | 7.9 m (100%) | 7.7 m (100%) | 3.5 m (67%) | 0.5 m (73%) |

![Learning to walk](walk_curve.png)

The thick lines are the runs we chose, the thin ones the other runs. The jump at 66 million is the start of the extra practice: there we added noise, so that the robot has to try new things again. Afterwards the walkers that practise with damage are clearly better than before. The thick blue line goes on from the thick orange one ("told, continued from never told").

### What this shows
1. **Practising with damage is what matters.** The walker that only ever met healthy robots walks perfectly, until something breaks. Then it is almost helpless.
2. **Luck is large.** The same recipe gave 54% and 78%. Whoever trains only once can't know what the recipe is worth (chapter 15, mistake 11).
3. **Being told what is broken did not help the walk.** We expected it to. To be sure, we made a comparison without luck: the same trained network, the same 1,000 extra rounds, once told and once not. Result: 96% and 95%. That difference is too small to mean anything.

### Why does it not help?
The walker sees the last three moments and its own last orders. From this it can already feel "this knee does not follow" and correct at once. It learned one **tough walk** that is good for all damages. A name for the damage adds nothing to that.

So what is the diagnosis good for? Not for *how* to walk, but for **what to do**: turn around or go on, which way to take, what to write in the report. Chapter 14 shows whether that is worth it.

The robot uses the told walker, the best of all runs by our rule.
