# 9. Getting up after a fall (`find_rolls.py`, `practice.py` class `Rising`, `train_rise.py`)

A second network with its own job. When the robot has fallen, the mind switches from the walking network to this one, and back again when it stands.

## The task
The robot starts on the ground in any position, up to completely upside down, and has 5 seconds.

| Reward | Why |
|---|---|
| for being more upright than a moment ago | shows the right direction immediately |
| for being upright, and for being high | the goal |
| for standing in the normal pose | so that it can walk on |
| minus for violent movements, slowly growing from 0 to full strength | if this is strong from the start, the robot learns to do nothing (this advice comes from the 2019 ANYmal paper) |

## Six tries until it worked
This was the hardest part of the project. The list shows how real RL work looks:

| Try | Standing at the end | What we learned |
|---|---|---|
| 1. Simple version | 7 to 16% | About the share that lands on its feet by luck. It learned nothing |
| 2. More joint range, softer penalties | 5 to 13% | Still nothing |
| 3. Fixed the learner (chapter 7) and started some robots in mid-air | about 25% | Better |
| 4. **Bigger movements** | about 45% | The main mistake: one unit of the network's output moved a joint by only 0.4 radians, but rolling over needs about 2. It was practically impossible to discover. Now one unit is 1 radian (`REACH`) |
| 5. Some robots start with a push that is already rolling them | about 50% | Side: solved. Flat on the back: still only 3% |
| 6. **Start halfway through a movement that works** | 94 to 97% | Solved |

## The trick of try 6
Random trembling 50 times per second almost never becomes one big smooth swing. So we first *searched*:

`find_rolls.py` makes 500 smooth random movements, keeps the best 40, makes 500 new ones like them, and repeats this 25 times (**cross-entropy method**). It finds a way to roll over in under a minute. But that movement is a recording: it works from one position only.

Then the RL practice starts 30% of the robots **somewhere in the middle of these movements**. From there, the end is easy to find. Once the robot knows the end, it learns the part before it, and so on back to the start. This idea is called a **reverse curriculum**. The paper HumanUP (2025, two-legged robots) has the same two stages: first find any way, then make it good.

![Learning curve](rise_curve.png)

For more than 1,000 rounds the curve stays between 55 and 68%. Then, around round 1,465, it discovers how to roll off its back and climbs to 94% within about 12 rounds. A jump like that is suspicious, so we checked it: the reward rises at the same time and the separate exam agrees. If we had stopped at round 1,400, we would have thought that 65% was the limit.

## Part two: walls
In the building the robot often falls beside a wall, and it had never practised that. So we continued from the saved network with new practice: half of the robots fall beside a wall, and some already lean on it at the start. This is called **fine-tuning**: don't start from zero, continue from something that already works. If it is still down after 6 seconds, it shakes all its motors for one second and tries again.

## Results
New robots that the network has never seen, 240 per box. "In 0.4 s" is the average time.

| | On its back | On its side | On its belly |
|---|---|---|---|
| Healthy | 100% in 0.4 s | 100% in 0.3 s | 100% in 0.2 s |
| Weak motor | 97% | 100% | 100% |
| Dead motor | 91% | 95% | 99% |
| Lower leg missing | 98% | 100% | 99% |
| On ice | 99% | 100% | 100% |

Knocked over beside a wall (half of the robots damaged):

| | Up after 3 s | Up after 20 s |
|---|---|---|
| Free floor | 97% | 98% |
| Beside a wall | 91% | 95% |
| Beside a wall, before the practice with walls | 82% | 85% |

The shaking helped the older network a little (85 → 88%), but not the new one. It stays in as a last try; it costs nothing.

**0.4 seconds is very fast.** The motors of this robot are strong for its weight. A real robot would need longer.

A healthy robot rolls from its back onto its feet:

![Robots getting up from their backs](../films/8_getting_up.mp4)
