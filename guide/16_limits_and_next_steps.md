# 16. Limits, next steps and questions

## What this project does not show
Say these things yourself before somebody asks. It shows that you understand your work.

- **It never touched a real robot.** Real motors are slower, hotter and noisier. The practice robots differ in weight, friction and motor strength, which helps, but does not prove anything.
- **The robot is told roughly where it is.** Finding this out itself (SLAM) is not built.
- **It knows the map from the start.** Only blocked paths are new.
- **The floor is flat**, with loose blocks up to 2.8 cm (8.4 cm in the hard buildings) and a slope of up to 2°. No stairs, no holes.
- **Only one problem at a time.** Two broken motors were never tested.
- **The diagnosis does not bring it home more often.** A tough walk without any diagnosis gets home just as often. The diagnosis helps with the decisions and the report (chapter 14).
- **It overlooks about half of the slippery floors**, and in very high rubble about one in four healthy robots reports a problem that does not exist.
- **The problems are clean.** A dead motor is completely dead. Real motors often fail slowly.
- **The robot's body is our own design**, not a model of one you can buy.

## What to do next, in this order
1. **Read the code with this guide beside you**, one file per evening. Change one number and predict what will happen before you run it.
2. **Two damages at once**, or a motor that gets weaker slowly.
3. **A real robot model:** replace the body with a Unitree Go2 or a Mini Pupper from the MuJoCo Menagerie.
4. **SLAM and Nav2** in ROS 2 instead of the given map. This is the best next step towards mobile robots.
5. **One real joint:** a servo with position feedback, about the size of lesson 1. Make it weak on purpose and see if the surprise network notices.

## Questions somebody could ask you

**What is your project in one sentence?**
A simulated four-legged robot that notices a problem, works out whether it is its own body or the world around it, and gets home.

**Why not one big network for everything?**
Parts can be tested one by one, and people can check the rules of the mind. When a mission fails, we can see which part was guilty.

**Why reinforcement learning for walking, but not for the decisions?**
Nobody can write down how to walk with a dead knee, but it is easy to try out millions of times. The decisions are few and clear. Rules are safer there, and they can be explained.

**What is PPO?**
A policy tries things out. A second network guesses how much reward to expect. Actions that turned out better than expected become more likely, but the policy may change only a little per round.

**Why does the critic see things that the robot can't measure?**
It is only used while training. Better feedback makes learning faster, and the finished robot does not need it.

**What does your network do that a simple rule can't?**
A simple method with averages finds a dead motor (94%) and a missing leg (100%) just as well. But it finds only 48% of the weak motors and 11% of the slippery floors, where our networks find 92 and 94%. And when the robot backs up, it falls from 81 to 62%, ours stays at 97%.

**Does the diagnosis help the robot to get home?**
No, and we checked it carefully. Practice with damage gives such a tough walk that a robot without any diagnosis gets home just as often. The diagnosis decides whether to go on or turn around, and it makes the report possible.

**How do you know that it did not just learn the simulator by heart?**
Every test robot and building is new; two kinds of problems were kept secret until the final exam; and a placebo test shows that it does not find problems that are not there.

**What was the hardest part?**
Getting up from the back. Six tries, and the main mistake was not in the learning but in the size of the movements (chapter 9).

**What would you do differently?**
Check the simulator with formulas on the first day. The mistake with the walls and the ice cost several trainings.

**What does "calibrated" mean?**
When it says 85% sure, it is right in about 85 of 100 cases. Networks are not like this by themselves; they have to be corrected on fresh data.

**Would it work on a real robot?**
Not directly. The first steps would be: a model of the real robot, measured motor data, more delay and noise in training, then careful tests with a rope.
