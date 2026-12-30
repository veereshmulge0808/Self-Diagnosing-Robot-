# 6. The robot's body and its world (`body.py`, `sim.py`)

## The body
| Part | Size |
|---|---|
| Trunk | 30 × 14 × 6 cm, 1 kg |
| Each leg | upper part 9 cm, lower part 9 cm, 0.11 kg |
| Whole robot | about 1.44 kg, stands 17 cm high |
| Motors | 12: every leg has **side** (swings sideways), **hip** (forward and back) and **knee** |
| Strongest push of a motor | 1.5 newton-metres |

**Why 12 motors and not 8?** In the third December experiment a robot without the sideways motors could learn to get up, but it worked on only 31 to 38% of slightly different robots. With 12 motors it was 83 to 97%.

`body_xml()` writes this as MJCF, MuJoCo's text format. The important words in it:

| Word | Meaning |
|---|---|
| `body` | a rigid part. Bodies inside bodies form a chain: trunk → upper leg → lower leg |
| `joint` | how a part can move compared to its parent, with limits (`range`) |
| `geom` | a shape with weight that can touch things |
| `freejoint` | the trunk is not fixed to anything: it can move and fall |
| `contype`, `conaffinity` | who can touch whom. Here the robot touches the world, but its legs do not touch each other |
| `position` (actuator) | a motor with P and D from lesson 1 inside. We give it a target angle |
| `connect` (equality) | a "glue" that is switched off. We use it for a caught foot |
| `tendon` | a rope. We use it for the cable problem |

## Time
| | |
|---|---|
| Physics step | 0.004 s |
| Decision of the robot | every 5 steps = 0.02 s = **50 times per second** |

The physics needs small steps to be right. The brain does not need to think that often.

## What the robot feels (42 numbers per moment)
| Numbers | What | Sensor on a real robot |
|---|---|---|
| 3 | tilt: where is "down"? | IMU (accelerometer) |
| 3 | turning speed | IMU (gyroscope) |
| 12 | joint angles, compared to the standing pose | encoders in the motors |
| 12 | joint speeds | encoders |
| 12 | its own last decision | memory |

It has **no camera, no foot sensors and no speed sensor**. How fast it really moves is unknown to it, exactly as on many cheap real robots.

**Tilt** is computed by `turn_back`: take gravity's direction in the world and look at it through the eyes of the tilted body. The orientation is stored as a **quaternion**, four numbers that describe a rotation without the problems that three angles have.

**The network sees the last 3 moments**, not only one. From one picture you can't see whether something is speeding up; from three you can.

## Sensors that lie a little
`feel()` adds two kinds of error: **noise** (different every moment) and an **offset** (a calibration error that stays with one robot for its whole life). Without this, the networks would learn to trust tiny differences that no real sensor can measure.

## Every robot and every world is different (domain randomisation)
`fresh(i)` makes a new robot in a new world: 

| What | How much |
|---|---|
| Trunk weight | ±25% |
| Load not in the middle | up to 3 cm |
| Strength of every motor | ±15% |
| Friction | 0.5 to 1.1 |
| Slope | up to 5° |
| Loose blocks | 40, up to 2.5 cm high |

**Why?** A network that practises in one perfect world learns tricks that only work there. If it has met thousands of different worlds, the exam world is just one more. This is the main trick that lets robots trained in simulation work in reality. Our second December experiment showed the opposite case: trained in a clean world, a score of 99% fell to 71% in the messy one.

## What can go wrong
| Group | Problems | What the simulator changes |
|---|---|---|
| Me | weak motor (12) | the motor gives only 20 to 50% of its push |
| Me | dead motor (12) | the motor gives nothing, the joint hangs loose |
| Me | lower leg missing (4) | the lower leg has no weight and touches nothing |
| The world | foot caught (4) | the foot is glued to its place |
| The world | slippery floor | friction 0.05 to 0.2 |
| The world | path blocked | a wall that is not on the map |
| **Secret** (me) | jammed joint | strong friction in the joint |
| **Secret** (world) | cable | a rope pulls the robot back |

With "nothing" that makes 35 possible answers. The two secret problems are **never used in any training**. They are the test for "what does it do when it meets something new?".

## Thousands of robots at once
`rollout` from MuJoCo runs many robots in parallel on all 12 processor threads. Our laptop simulates about 80,000 decisions per second. One robot in real life would need 27 minutes for that, so **the simulation runs about 1,600 times faster than real time.** Without this, reinforcement learning would be impossible.

## Two tricks
**Changing the size of a wall** needs `resize()`. MuJoCo stores three sizes for every shape: the real one, a ball around it and a box around it. It uses the ball and the box to skip contacts that are impossible anyway. Whoever changes only the first one gets walls that robots can walk through. That happened to us (chapter 15, mistake 1).

**A slope** is made by tilting gravity instead of the floor. For the robot this is exactly the same, and the floor stays simple.
