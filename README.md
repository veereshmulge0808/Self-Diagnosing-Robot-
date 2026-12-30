# Self-Diagnosing Robot

**A simulated four-legged robot that works out what is wrong: its own body, or the world around it.**

![The robot in a collapsed building](guide/cover.jpg)

A small robot with 12 motors walks into a collapsed building to reach a target. On the way something goes wrong, and nobody tells it what. A motor may die, a leg may break off, a foot may get caught, or a wall may block the path. To the robot these can feel alike, but they need opposite reactions: a broken robot should come home, a blocked robot should find another way.

## What it does
- **Walks with a broken body**, for example with a dead motor or a missing lower leg, and gets up after a fall
- **Notices a problem**, usually within 1 to 2 seconds, using only its joint sensors and its sense of balance
- **Tests itself** with a short step back, then decides: *me*, *the world*, or *I don't know*
- **Reacts and reports**: it goes home or finds another way, and says what happened

## How it works
| Part | Method |
|---|---|
| Walking and getting up | reinforcement learning (PPO), practised with damage |
| Finding the problem | recurrent neural networks (GRU), and a second network that measures surprise |
| Finding the way | A* on a map |
| Deciding | clear rules written by hand |

Built with Python, MuJoCo, PyTorch and ROS 2.

## Results
Final test in new buildings, 450 missions for each column:

| | Normal rubble | High rubble |
|---|---|---|
| Got home | 100% | 94% |
| Report was right (known problems) | 90% | 86% |

The test also showed that knowing the damage does **not** bring the robot home more often. It helps the robot to decide when to turn back, and it tells people what happened. Everything is in simulation; it has not been tested on a real robot.

## Try it
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd robot
../.venv/bin/python check.py                                                          # tests every part
../.venv/bin/python film_mission.py "dead back left knee motor" --out my_mission.mp4  # films one mission, needs ffmpeg
```

## More
- [**The guide**](guide/robot_guide.pdf) explains every part from zero, in simple words
- [**Films**](films) of eight situations
- `lesson_1` to `lesson_4`: small lessons that lead up to the robot
- `ros2`: the same robot as four ROS 2 nodes
