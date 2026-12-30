# 15. Every mistake, and what it teaches

A finished project looks as if everything had worked at once. It did not. This list is probably the most useful page of the guide, because **finding out why something does not work is the main skill in robotics**. It is also the best thing to talk about in an interview.

## How we search for a mistake
1. **Look at single cases, not only at the average.** Read the log of one mission that went wrong.
2. **Measure one thing at a time.** Is it the walk, the feeling or the mind? The robot that is "told the truth" exists for this: if it fails too, the diagnosis is not the problem.
3. **Make the smallest test that shows the mistake.**
4. **Fix the cause, not the sign of it.** Then write a check, so that it never comes back unseen (`check.py`).

## The list

### 1. Robots walked through walls
**Seen:** in one mission the robot stood still forever. Its position was 20 cm *outside* the building.
**Cause:** before MuJoCo calculates a contact, it asks quickly "could these two touch at all?", using a ball around each shape. We changed the length of the walls later, but the ball kept its old size. So long walls were solid only near their middle.
**It was worse than it looked:** the slippery floor had the same mistake. In training the "ice" ended after about 70 cm, while the examples still said "slippery". The networks had learned from wrong answers, and slippery floor was the answer they mixed up most often.
**Fix:** `resize()` in `sim.py` changes all sizes together, and everything was trained again.
**Lesson:** *when the simulator lies, everything that learned from it is wrong too. Check the physics with a formula.* Our check: on ice a tilted robot must slide ½·g·(sin a − 0.1·cos a)·t² = 1.98 m. Measured: 2.01 m.

### 2. The network learned nothing, because its movements were too small
**Seen:** getting up stayed at 7 to 16%, whatever we changed in the reward.
**Cause:** one unit of output was 0.4 radians. Rolling over needs about 2.
**Lesson:** *before you change the learning, ask if the robot could do it at all.*

### 3. The robot did what was rewarded, not what was meant
**Seen:** it dragged a foot; it trembled 9 times per second; damaged robots stood still instead of turning.
**Cause:** each of these gave more points than what we wanted.
**Lesson:** *when a robot behaves strangely, calculate the reward of the strange behaviour.*

### 4. Back right 0 of 6, back left 6 of 6
**Seen:** the same damage on the other side gave a completely different result.
**Lesson:** *an average of 75% can hide one case with 0%.* Look at every group separately. Fix: every experience is also learned as a mirror image.

### 5. Training did not look like the real use
**Seen:** the feeling networks were 97% right in their own exam but raised false alarms in the building.
**Cause:** the examples had no turning on the spot, no dense rubble, and always started listening at the beginning of a walk.
**Lesson:** *an exam that looks like the training is too easy.* Test the whole system as well.

### 6. The critic drowned the actor
**Seen:** the walk improved very slowly.
**Cause:** both networks shared one limit for the size of their steps. The numbers of the critic were much larger, so almost nothing was left for the actor.
**Fix:** scale the rewards and limit both separately.

### 7. It never forgot its worries
**Seen:** on slippery floor the robot stopped every 2 seconds to find out what was wrong, although it already knew, until the battery was empty.
**Lesson:** *after a decision, the thing that triggered it must not trigger it again.*

### 8. It walked into the same wall 50 times
**Cause:** it had marked both possible ways as "expensive", with the same price. So it always chose the same one again.
**Fix:** every new bump at the same place adds to the price. Sooner or later the other way is cheaper.

### 9. It sat down and did not notice
**Seen:** with a dead back hip, some robots sat down on their back legs while walking backward. The trunk was still almost upright, so it was not counted as a fall.
**Fix:** a trunk that stays below 13 cm for 2 seconds also means "get up".

### 10. It could not get up beside a wall (and the test was wrong too)
**Seen:** a robot leaned on a wall for 97 seconds. A quick test said: 92% get up on free floor, only 60% beside a wall.
**Fix 1:** walls in the practice, also starting positions in which the robot already leans on the wall.
**But the test still said 60%.** The robots that failed all hung 24 cm high. Reason: the test put them so close that their legs started *inside* the wall. That can't happen in reality.
**Fix 2:** a fair test. Robots stand beside a wall and somebody knocks them over. Old network 85%, new network **95%**.
**Lesson:** *when a result does not move at all, although you changed something important, look at the test.*

### 11. We blamed the wrong thing
**Seen:** after the ice was real (mistake 1), a new walk was clearly worse with damaged legs: score 0.74 instead of 0.79. Nothing else had changed, so the ice had to be guilty.
**Test 1:** smaller puddles instead of endless ice. 0.69. Even worse.
**Test 2:** no ice at all. At round 700 it was at 0.66, just as low as with ice.
**Cause:** none. The first run had simply been **lucky**. The same recipe gives a different result every time, because learning starts from random numbers.
**Lesson:** *one run is no proof, neither good nor bad.* Now every kind of walker is trained three times, and all kinds get the same rule for choosing the best run.

### 12. The robot that knew more learned less
**Seen:** the walker that is *never told* what is broken learned faster than the one that *is* told. That can't be right: the second one has all the information of the first, and more.
**Cause:** every input is scaled to the same size: minus the average, divided by the spread. A damage flag is almost always 0, so its spread is tiny, and a "1" became **7.7**. All other inputs were between −2 and 2. The flag shouted so loudly that the network could hardly hear its joints.
**Fix:** yes/no inputs are not scaled (`plain` in `ppo.py`). Now both learn equally fast.
**Lesson:** *look at the numbers that really arrive at the network.* And: a result that can't be right is a gift. It shows you where to look.

### 13. An idea we were sure about was wrong
**The idea:** a robot that knows what is broken walks better. The whole plan had this in it.
**Seen:** the told walkers were slightly *worse* in all three runs: 54, 57 and 79% against 58, 73 and 93% (healthy and damaged robots together).
**Test:** take one trained network, copy it, and practise 1,000 rounds with each copy. One is told what is broken, the other is not. Everything else is the same, also the luck of the start.
**Result:** 96% and 96%. Telling does not harm, and it does not help either.
**Lesson:** *compare from the same start when luck is large.* And: *write down the result that you did not want.* The report and the decisions still need the diagnosis, the walk does not.

### 14. A check that was wrong itself
One check of a dead knee failed although the robot was right; our idea of how a dead knee moves was wrong.
**Lesson:** *when a test fails, the mistake can also be in the test.*

### 15. An exam in which everybody gets 100%
**Seen:** in the first full practice exam our robot got home in 210 of 210 missions. So did the robot that never asks what is wrong.
**Meaning:** not "both are perfect" but "the exam is too easy to see a difference".
**Fix:** a harder building with blocks three times as high. Immediately we saw things that the easy exam had hidden: our robot took high rubble for a problem and raised up to 47 false alarms in one mission; others tried the same rubble 30 times, with their legs hanging between the blocks. It also showed for the first time what telling "me" from "the world" is worth (chapter 14).
**Lesson:** *an exam must be so hard that something goes wrong.* Otherwise you learn nothing from it.

### 16. The robot that fell silent
**Seen:** one robot stood in the rubble for 200 seconds and wrote nothing in its log.
**Cause:** "am I stuck?" was only asked while it tried to walk *forward*. This robot wanted to *turn* and could not. And robots that did notice it always tried the same escape: straight back, into the same block.
**Fix:** notice both, and try another direction every time. On the same 120 hard missions, the tough robot got home in 93% instead of 88%, ours in 88% instead of 82%. (That is a good sign, not a proof: with 120 missions a difference of 5 points can still be luck.)
**Lesson:** *for every state, ask: how does the robot get out of it if nothing works?*

### 17. The right answer was counted as wrong
**Seen:** two robots reported "back left foot caught", which was true, and got no point.
**Cause:** both had said the same thing once before, as a false alarm. The program saved every answer only once, with the time of the first one. So the right answer seemed to come before the problem.
**Lesson:** *read the cases that count as failures.* Some of them are mistakes of the exam. (And read some of the successes too: there it can go wrong in the other direction.)

### 18. A nice result that was only luck
**Seen:** in the first hard practice exam, our robot got home with a broken body in 100% of the missions, the tough robot that never asks in only 91%. Exactly what we had hoped for!
**Then:** the final exam, with new buildings: 98% against 97%. No difference.
**Lesson:** *be most careful with the results you like.* Nobody checks a good result as strictly as a bad one. That is why the final exam uses new buildings and runs only once.

### 19. 100% was too good
In the first experiments in December one method was right 100% of the time. That was a mistake: in the simulator a problem changed something that the robot could not have felt in reality. This is why there is a **placebo test** now (chapter 10).
**Lesson:** *distrust perfect results.*
