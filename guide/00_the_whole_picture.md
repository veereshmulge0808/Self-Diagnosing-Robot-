# 0. The whole picture

## The idea in three sentences
A small four-legged robot walks into a collapsed building to reach a target. On the way something goes wrong, and **nobody tells the robot what**: a motor dies, a leg breaks off, a foot gets caught, the floor is slippery, a wall fell across the path. The robot must feel that something is wrong, work out **"is it my body, or is it the world around me?"**, react in the right way, get home and report.

## Why this is interesting
- **For real robots:** a rescue robot is sent where people can't go. If it fails inside, nobody can repair it. A robot that knows what is wrong with it can still come home and save the next robot from the same place.
- **For research:** many robots can keep walking with a broken leg. Fewer can *say* what is broken. "My body or the world?" is the hard part, because both feel the same at first: the leg does not do what it was told to do.
- **For learning:** it contains almost everything a robotics job asks for: control, machine learning, reinforcement learning, simulation, planning, ROS 2, and honest testing.

## One mission, from start to end
1. The robot gets a map of the building. **A\*** finds the best way to the target (chapter 11).
2. The mind says "walk forward at 0.45 m/s, turn a bit left". The **walking network** turns this into 12 motor targets, 50 times a second (chapter 8).
3. All the time the **feeling networks** listen: does this feel normal? If not, what is it? (chapter 10)
4. Suddenly the back left knee motor dies. After about a second the alarm goes off.
5. The robot stops and **backs up a little**. This is a small experiment: a wall in front feels different when you walk away from it, a dead motor does not.
6. It decides: "It is me: dead back left knee motor, 97% sure." So it is no use to go on: it turns around (chapter 12). Its walking network has practised with every damage, so it can still walk (chapter 8).
7. It goes home the smoothest way. If it falls, the **get-up network** takes over (chapter 9).
8. At home it reports: "My body: dead back left knee motor."

## Who does what
![Who does what: the mind gives orders to the walking network, the body feeds the feeling networks, and they tell the mind what is wrong](who_does_what.svg)

| Part | How it was made | File |
|---|---|---|
| Body and world | written by hand, physics by MuJoCo | `body.py`, `sim.py` |
| Walking | learned by trial and error (RL) | `practice.py`, `train_walk.py`, `ppo.py` |
| Getting up | learned by trial and error + shown examples | `practice.py`, `train_rise.py`, `find_rolls.py` |
| Feeling | learned from examples with answers | `feel.py`, `train_feel.py` |
| Map and way | classic algorithm (A\*) | `building.py` |
| Mind | clear rules written by hand | `mission.py` |

Notice the mix. **Learning is used where nobody can write down the rules** (how do you walk with a dead knee?). **Hand-written rules are used where people can understand and check them** (what to do when the path is blocked). Most real robots are built in this way.

## How this guide is ordered
| Chapters | What |
|---|---|
| 1 | the words |
| 2 to 5 | the four lessons: PID, learning from data, neural networks, trial and error |
| 6 to 12 | the robot, part by part |
| 13 | the same robot as ROS 2 nodes |
| 14 | the final exam: does it work, and how do we know? |
| 15 | every mistake on the way, and what it teaches |
| 16 | limits, next steps, questions an interviewer could ask |

Each lesson is a small version of a part of the big robot. If a chapter about the robot is hard, go back to its lesson.
