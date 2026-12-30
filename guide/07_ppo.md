# 7. The learner, line by line (`ppo.py`)

PPO means **Proximal Policy Optimization**. "Proximal" = stay close. Its main idea: *improve, but never change too much at once.* The same file teaches the leg of lesson 4, the walk and the getting up.

## The two networks
| | Actor | Critic |
|---|---|---|
| Question | What should I do? | How good is my situation? |
| Input | only what the robot can feel | also things only the simulator knows (real speed, real damage, feet on the ground) |
| Output | 12 numbers, one per motor | 1 number |
| Used on the finished robot | yes | **no, only while training** |
| Size | 256 → 128 → 64 hidden numbers | the same |

**Why may the critic cheat?** It is only a teacher. A better teacher gives better feedback, and the finished robot does not need it. This is called an **asymmetric** or **privileged** critic.

**`Scale`** brings every input to average 0 and spread 1, using averages of everything seen so far. Only the yes/no inputs ("what is broken") stay as they are; chapter 15, mistake 12 shows what happens otherwise.

## 1. Try things out
```python
chances = actor.chances(s)      # a bell curve around the decision, for every motor
action = chances.sample()       # pick from it: mostly near the middle, sometimes far away
```
The width of the bell curve (`spread`) is how curious the robot is. It is learned too: at first wide, later narrow. 1,536 robots each make 24 decisions, so every round has 36,864 examples.

## 2. Was it better than expected?
```python
surprise = R[t] + gamma * after * going - V[t]
total = surprise + gamma * lam * going * total
```
- `V[t]` is what the critic expected. `R[t] + gamma * after` is what really came, plus the value of where the robot ended up.
- The difference is the **advantage**. Above 0: that was better than expected, do it more often.
- `lam` (0.95) mixes looking one step ahead (exact, but trusts the critic) with looking many steps ahead (does not need the critic, but is noisy). This is **GAE**, generalised advantage estimation.
- `going` is 0 when the robot fell: after a fall there is no future.
- `cut` is for tries that ended only because the time was over. There *would* have been a future, so the critic's guess is added.

## 3. Make good choices more likely, carefully
```python
ratio = (now.log_prob(A) - L).exp()     # how much more likely is this choice than before?
gain = min(ratio * better, clamp(ratio, 0.8, 1.2) * better)
```
If a choice was good, making it more likely gives a gain. But beyond 1.2 times there is **no extra gain**, so the network has no reason to run too far. That is the "proximal" part.

**Why is care so important?** In normal deep learning the data stays the same. Here the robot makes its own data. One bad step → it falls all the time → it only sees falling → it can't recover.

The second safety net is `kl`, a measure of how different the new policy is from the old one. Too different: smaller steps. Hardly different: bigger steps.

**Entropy** is a small bonus for staying curious, so that it does not settle on the first thing that works.

## Two mistakes we found and fixed
1. **The critic drowned the actor.** Both networks shared one limit on the size of a step. The critic's numbers were up to 100 times bigger, so it used up the whole limit. Now each network has its own limit, and rewards are multiplied by (1 − gamma), so the critic simply guesses "the average reward from here on". After this fix the walking robot fell 1.3 times per minute at round 150. Before, it was 14.6. (The joint limits and one part of the reward changed at the same time, so this is not a perfectly clean comparison.)
2. **The first step was too big.** The learning rate could jump to 0.01 in the very first round and ruin the start. It is now limited to 0.001.
