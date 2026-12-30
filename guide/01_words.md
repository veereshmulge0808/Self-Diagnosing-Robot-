# 1. The words

Come back to this page whenever a word is unclear.

## Robot
| Word | Meaning |
|---|---|
| **Joint** | a place where two parts can move against each other |
| **Motor / actuator** | what moves a joint |
| **Torque** | turning force, in newton-metres (Nm). 1 Nm = about 100 g hanging on a 1 m long arm |
| **Sensor** | what the robot measures with. Ours: joint angles, joint speeds, an IMU |
| **IMU** | a chip that feels tilt and turning speed |
| **Radian** | another unit for angles. 1 radian = 57.3 degrees, a half turn = 3.14 |
| **Controller** | the rule that turns "what I want" and "what I measure" into a motor command |
| **PID** | the most used controller: push against the error now (P), the error summed up over time (I), and the speed of change (D) |
| **Simulator** | a program that calculates physics. Ours is MuJoCo |
| **Sim-to-real gap** | things that work in the simulator but not on the real robot |
| **State machine** | a program that is always in exactly one state ("go", "test", "rise") with clear rules for changing |

## Learning
| Word | Meaning |
|---|---|
| **Model** | a formula with numbers in it that can be adjusted |
| **Parameters / weights** | the numbers that are adjusted |
| **Loss** | one number that says how wrong the model is. Learning = making it smaller |
| **Gradient** | tells for every parameter: which direction makes the loss smaller, and how strongly |
| **Gradient descent** | take a small step in that direction, again and again |
| **Learning rate** | how big the step is |
| **Training data / test data** | what it learns from / what it is examined with. Never the same |
| **Overfitting** | it learned the examples by heart instead of the rule |
| **Neural network** | layers of simple units: multiply, add, bend |
| **Activation** | the bend. Without it many layers would be just one |
| **Batch** | a small pile of examples for one step |
| **Ensemble** | several networks that vote |

## Trial and error (reinforcement learning, RL)
| Word | Meaning |
|---|---|
| **Policy / actor** | the network that decides what to do |
| **Observation** | what the policy sees |
| **Action** | what the policy does |
| **Reward** | points after every action |
| **Episode** | one try, from start to end or to a fall |
| **Value / critic** | a guess: how much reward will still come from here? |
| **Discount (gamma)** | how much later reward counts compared to reward now |
| **PPO** | the learning method we use: improve, but only in small safe steps |
| **Curriculum** | first easy, then harder |
| **Domain randomisation** | every practice robot is a bit different, so that the policy works on all of them |

## Finding the way and ROS
| Word | Meaning |
|---|---|
| **Grid map** | the floor cut into squares, each with a price |
| **A\*** | finds the cheapest way through the grid |
| **Pure pursuit** | walk towards a point a little further along the way |
| **ROS 2** | the usual framework for robots: small programs (nodes) that send each other messages (topics) |

## Testing
| Word | Meaning |
|---|---|
| **Baseline** | a simple method to compare with. Without one, a result says nothing |
| **Seed** | the start number of the random generator. The same seed gives the same "random" numbers |
| **Ablation** | take one part away and look at what changes: is it really useful? |
| **Calibration** | is it right 85% of the time when it says "85% sure"? |
| **Held-out test** | problems that stay secret until the very end |
| **Placebo test** | a fake problem. A good test must *not* find it |
