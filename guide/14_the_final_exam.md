# 14. The final exam: does it work, and how do we know?

Building something that works once is easy to do by luck. The question here is: **how often does it work, and compared with what?**

## The rules of the exam
1. **New buildings and new robots.** The final buildings have numbers from 50,000 on. No training and no earlier test ever used them. Every robot has a different weight, friction, motor strength and sensor error.
2. **Two secret problems.** The jammed joint and the cable were never used in any training. The robot can't have learned them.
3. **Once.** The final exam runs one time, after everything is finished. If we changed something after seeing the result and tried again, the exam would slowly turn into training.
4. **Comparison.** All kinds of robots get exactly the same buildings, the same problems and the same rules.
5. **Every group is counted alone.** An average can hide a group that never gets home.

## Two kinds of buildings
In our practice exam, every robot with a tough walker got home in 100% of the missions. That sounds great, but **a test in which everybody gets 100% can't tell good from bad.** So there are two versions:

| Building | Loose blocks |
|---|---|
| **Normal** | up to 2.8 cm high, about as in the practice (2.5 cm) |
| **Hard** | up to 8.4 cm high, half the height of the robot. The walking and the get-up network never practised this. The feeling networks did (chapter 10 explains why) |

How did we choose 8.4 cm? By a rule that was fixed *before* we saw any result: as high as possible while about 90% of the healthy robots still get home. We used the robot "tough, never asks" to find it, not our own. Whoever tries heights until their own robot wins is cheating.

## The robots that take part

| Name | Walker | Feels? | Backs up to test? | What it shows |
|---|---|---|---|---|
| **full** | told | yes | yes | our robot |
| **no back-up test** | told | yes | no | is the small experiment useful? |
| **alarm only** | told | only *that* something is wrong, not *what* | no | does it help to tell "me" from "the world"? It goes home at every alarm |
| **told the truth** | told | gets the right answer for free | not needed | the best that is possible with this walk |
| **tough, never asks** | trained with damage, never told | no | no | is the diagnosis needed at all? |
| **simple** | only ever healthy | no | no | a normal robot without any of our ideas |

All six can get up after a fall and look for another way when they are stuck. So the simple ones are not weak on purpose. **A comparison with a bad opponent proves nothing.**

Taking one part away to see what it is good for ("no back-up test") is called an **ablation**.

## What is measured
| Word | Meaning |
|---|---|
| **Got home** | it stood at home again before the battery was empty (240 s) |
| **Target** | it reached the target first |
| **Right side** | the report says correctly: fine, me or the world |
| **Right name** | also the exact motor, leg or thing is right |
| **I don't know** | it said honestly that it does not know |

## Results
5,400 missions: 6 robots × 9 kinds of problems × 50 missions × 2 buildings. In brackets is the range in which the true value lies with 95% certainty. **When two ranges overlap a lot, the difference can be luck.**

### Normal building
| Robot | Got home | Home with a broken body | Target reached when the world was the problem | Right report (known problems) |
|---|---|---|---|---|
| **full (ours)** | 100% (99–100) | 100% (98–100) | **100%** (98–100) | **90%** (87–93) |
| no back-up test | 100% (99–100) | 100% (98–100) | 95% (91–98) | 86% (82–89) |
| alarm only | 100% (99–100) | 100% (97–100) | 20% (14–27) | – |
| told the truth | 100% (99–100) | 100% (98–100) | 100% (98–100) | 100% |
| tough, never asks | 100% (99–100) | 100% (98–100) | 100% (98–100) | – |
| simple | 84% (81–87) | **55%** (47–63) | 100% (98–100) | – |

### Hard building
| Robot | Got home | Home with a broken body | Target reached when the world was the problem | Right report (known problems) |
|---|---|---|---|---|
| **full (ours)** | 94% (91–96) | 98% (94–99) | **90%** (84–94) | **86%** (82–89) |
| no back-up test | 98% (96–99) | 100% (97–100) | 46% (37–54) | 61% (55–66) |
| alarm only | 99% (98–100) | 100% (97–100) | 8% (4–14) | – |
| told the truth | 94% (91–96) | 97% (93–99) | 94% (89–97) | 100% |
| tough, never asks | 96% (94–97) | 97% (93–99) | 97% (92–99) | – |
| simple | 68% (64–72) | **37%** (30–45) | 91% (86–95) | – |

"–" means that this robot can't give a report about what is wrong.

![Got home](got_home.png)

![Right report](report_right.png)

## The secret problems
Nobody ever showed these two to the robot. It does not even have a word for them.

| | Right side | "I don't know" | Only the wrong side | Noticed nothing |
|---|---|---|---|---|
| Jammed joint, normal building | **84%** "me" | 16% | 0% | 0% |
| Cable, normal building | **100%** "the world" | 0% | 0% | 0% |
| Jammed joint, hard building | **80%** "me" | 20% | 2% | 0% |
| Cable, hard building | **78%** "the world" | 2% | 2% | 18% |

(In the hard building one robot can say two things, so a row can add up to more than 100%.)

- **The jammed joint:** in 42 of 50 cases it named *exactly the right one of 12 joints*. It called it "weak" or "dead", because it does not know the word "jammed". For a mechanic that is just as useful.
- **The cable:** it always said "path blocked". From the inside that is a good description: something outside holds me back. Backing up loosens the cable, so its reaction was right as well.

## What we can say
1. **Practice with damage is worth the most.** With a broken body, the simple robot gets home in 55% (normal) and 37% (hard) of the missions, ours in 100% and 98%. With a lower leg missing, the simple one gets home in 0 of 100 missions.
2. **"Me or the world?" is worth asking.** The robot that only has an alarm goes home every time, also when just a path is blocked. It reaches the target in only 20% and 8% of those missions, ours in 100% and 90%.
3. **The small experiment is worth it when it gets difficult.** In the hard building, backing up raises the right reports from 61% to 86%. In the normal building it is only 86% to 90%, and that could be luck.
4. **It copes with problems that it has never met,** and it very rarely blames the wrong side.

## What we can't say, and what does not work
1. **Knowing what is broken does not bring our robot home more often.** "Tough, never asks" got home in 100% and 96%, ours in 100% and 94%. That is the same. The tough walk alone is good enough.
2. In a practice exam it had looked different (broken body, hard building: 100% against 91%), and we were already happy about it. The final exam says 98% against 97%. **It was luck.** This is exactly why the final exam exists.
3. **Slippery floor is noticed in only about half of the cases** (54% right in the normal building). First we thought that these robots had never stepped on the ice. We measured it: all 50 did, for more than 2 seconds. Our explanation: they walk so steadily that a puddle of 72 cm hardly disturbs them, and noticing takes about 2 seconds. So the robot is not in danger, but the report is not complete.
4. **False alarms in high rubble.** When nothing at all was wrong, 26% of the robots in the hard building still reported a problem (16–40). In the normal building it was 6% (2–16).

## So what is the diagnosis good for?
Not for the walking, and in our simulation not for getting home. It is good for three things:
- **the decision:** go on when the world is the problem, turn around when the body is;
- **less time with a broken body:** with damage our robot is back after 33 s instead of 42 s (normal) and 39 s instead of 74 s (hard). In our simulation walking on with a broken leg has no price. On a real robot it does: the damage gets worse. But this is an argument, not a result of ours;
- **the report:** the people outside learn what happened, and what the next robot has to be prepared for. The tough robot comes home with a dead motor and says nothing.

If you only want a robot that gets home, train a tough walk and stop there. If you want a robot that knows what happened, you need the rest.

## See it
A dead motor, from the start to the report. The white boxes at the top right are what the robot knows and feels. The red line is hidden from it.

![A mission with a dead motor](../films/1_dead_motor.mp4)

A problem it had never met: a jammed joint.

![A mission with the secret jammed joint](../films/6_secret_jammed_joint.mp4)

The folder `films` has six more: a missing leg, a blocked path, a caught foot, the hard building, the cable, and getting up.

