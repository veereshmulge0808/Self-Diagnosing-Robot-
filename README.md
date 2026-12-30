# Robot project

A simulated four-legged robot walks into a collapsed building. Something goes wrong, and nobody tells it what. It works out whether the problem is **its own body or the world around it**, reacts, gets home and reports.

## What came out
| Final exam, 450 missions for each building | Normal building | Hard building |
|---|---|---|
| Our robot got home | 100% | 94% |
| Its report was right (known problems) | 90% | 86% |
| With a broken body it got home | 100% | 98% |
| The same for a robot that never practised with damage | 55% | 37% |

A jammed joint and a cable were kept secret until this exam. The robot put them on the right side ("me" or "the world") in 84% and 100% of the normal missions. Knowing what is broken does **not** make it get home more often; it makes the right decision and the report possible. All results, also the bad ones: chapter 14 of the guide.

**Start with the guide: [`guide/robot_guide.pdf`](guide/robot_guide.pdf).** It explains every part from zero, with pictures. The same guide with moving films is `guide/guide.html`: download it and open it in a browser.

| Folder | What is inside |
|---|---|
| `lesson_1` to `lesson_4` | four small lessons: PID, learning from data, neural networks, trial and error |
| `robot` | the robot: body, walking, getting up, feeling, map, mind, exams |
| `ros2` | the same robot as four ROS 2 nodes |
| `guide` | the full explanation |
| `films` | eight films: a dead motor, a missing leg, a blocked path, a caught foot, the hard building, the two secret problems, getting up |

## Set up
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # films also need the program ffmpeg
```

## Lesson 1: one swinging joint
Hold a leg still at 90 degrees. The loop is the same as in every robot: **sense, decide, act**.

| File | What it is |
|---|---|
| `lesson_1/joint.py` | The simulated leg. No changes needed |
| `lesson_1/controller.py` | The controller: your PID |
| `lesson_1/run.py` | Runs it and draws a graph |
| `lesson_1/check.py` | Tells you if your code is right |
| `lesson_1/compare.py` | Healthy leg, weak motor and heavier weight on one graph |

```bash
cd lesson_1
../.venv/bin/python run.py --drop --watch    # motor off
../.venv/bin/python run.py --watch           # your controller
../.venv/bin/python check.py
```

## Lesson 2: an arm that measures itself
An arm with two parts finds out how long they are from where its hand ends up: **collect data, guess, measure the gap, correct the guess**.

| File | What it is |
|---|---|
| `lesson_2/arm.py` | The simulated arm |
| `lesson_2/learn.py` | The learning: gap, gradient descent, noticing a change |
| `lesson_2/run.py` | Runs it and draws graphs |
| `lesson_2/check.py` | Tests every step |

## Lesson 3: a neural network that is surprised
| File | What it is |
|---|---|
| `lesson_3/arm.py` | A moving arm with things that can go wrong |
| `lesson_3/network.py` | A neural network written by hand, with backpropagation |
| `lesson_3/with_torch.py` | The same with PyTorch |
| `lesson_3/run.py`, `check.py` | Results with graphs, and tests |

## Lesson 4: trial and error
| File | What it is |
|---|---|
| `lesson_4/legs.py` | One leg that is too weak to swing up directly |
| `lesson_4/q_learning.py` | A table that learns from reward |
| `lesson_4/run.py`, `check.py` | PID against table against PPO, and tests |

Every lesson runs the same way: `cd lesson_3 && ../.venv/bin/python run.py` and `../.venv/bin/python check.py`.

## The robot
All commands from the folder `robot`, with `../.venv/bin/python` in front.

| Command | What it does |
|---|---|
| `check.py` | tests every part |
| `film_mission.py "dead back left knee motor" --building 1003 --out ../films/my_mission.mp4` | one mission as a film |
| `exam_walk.py`, `exam_orders.py` | how far and how exactly it walks with every damage |
| `exam_rise.py`, `exam_rise_wall.py` | getting up on free floor and beside a wall |
| `exam_feel.py`, `placebo.py` | does it find the right problem, and only real ones? |
| `exam_mission.py` | whole missions, compared with simpler robots. `--rubble 3` = the hard building |
| `exam_summary.py` | the table of the final exam, with the range of luck |
| `film_rise.py` | a film of robots getting up |
| `film_cover.py` | takes the cover picture of the PDF guide |
| `make_graphs.py` | draws the graphs of the guide from the saved results |
| `train_walk.py told`, `train_rise.py told`, `train_feel.py` | train the networks again (needs an NVIDIA graphics card) |
| `choose_walker.py` | compares all trained walkers and keeps the best run of each kind |

| File | What it is |
|---|---|
| `body.py`, `sim.py` | the robot's body, its world and everything that can go wrong |
| `ppo.py`, `practice.py` | the learner, and the practice for walking and getting up |
| `feel.py` | the networks that notice and name problems |
| `simple.py` | a simple method for the same job, to compare with |
| `brain.py` | loads the networks and keeps the last three moments |
| `building.py` | random buildings, the map and A* |
| `mission.py` | the mind and the whole mission |

## ROS 2
```bash
cd ros2
./run.sh                                      # needs Docker, nothing else is installed
./run.sh problem:="path blocked" speed:=2.0
```

## The guide
The chapters are the `.md` files in `guide`. After a change, in the folder `guide`: `../.venv/bin/python build.py` makes the web page and `../.venv/bin/python make_pdf.py` makes the PDF (needs Google Chrome, ffmpeg and pdftotext).
