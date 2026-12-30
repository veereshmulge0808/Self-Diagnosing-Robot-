# 2. Lesson 1: hold one leg still (PID control)

**Folder:** `lesson_1`. **Question:** how does a robot hold a joint at the angle we want?

## The setup
One leg, 30 cm long, with 0.5 kg at the end. One motor in the joint. 0° means hanging down, 90° means straight out to the front. The goal is to hold it at 90°.

`joint.py` describes this leg for **MuJoCo**, the physics simulator. MuJoCo moves time forward in steps of 0.002 seconds and works out gravity, weight and motor push at every step.

## The loop behind every robot
```python
angle, speed = data.qpos[0], data.qvel[0]                   # sense
data.ctrl[0] = controller.motor(angle, speed, target, dt)   # decide
mujoco.mj_step(model, data)                                 # act
```
Sense, decide, act. This runs 500 times per second. Everything later in the project, even the big neural networks, sits in the middle line.

## The controller, piece by piece
```python
error = target - angle
self.total = self.total + error * dt
return KP * error - KD * speed + KI * self.total
```

| Part | In words | What goes wrong without it |
|---|---|---|
| **P**: `KP * error` | The further away, the harder it pushes | Nothing moves |
| **D**: `- KD * speed` | A brake: the faster it moves, the more it slows down | It swings past the target again and again |
| **I**: `KI * total` | A memory: adds up all past error and keeps pushing until it is gone | It rests too low |

![P, PD and PID](../lesson_1/three_steps.png)

**Why does it swing with P only?** At 90° the error is 0, so the motor pushes with 0, but the leg still has speed and flies past. Like a car without brakes.

**Why does it rest at 73° with P and D?** Gravity pulls the leg down all the time. To hold against gravity the motor must push. With P alone, a push needs an error. So the leg sinks until the error is big enough: that is at 73°. This is called the *steady-state error*.

**Why does I fix it?** As long as any error is left, `total` keeps growing, and so does the push. It only stops growing when the error is exactly 0.

**What are KP, KD and KI?** Three numbers we choose (5, 0.3 and 5). Choosing them is called *tuning*. Too much P: it shakes. Too much D: slow and nervous about sensor noise. Too much I: it overshoots, because the memory first has to be "unlearned" again (that is why step 3 goes up to 113° at first).

## The first "me or the world?"
`compare.py` tests three legs with the same controller: healthy, a motor with only 60% strength, and a heavier weight of 0.8 kg.

![Three legs](../lesson_1/compare.png)

- All three end at 90°. **From the outside you see nothing wrong.**
- Inside, the memory part pushes harder: 1.55 (healthy), 2.58 (weak motor), 2.43 (heavy weight). So the robot can *feel* that something changed.
- But weak motor (**me**) and heavy weight (**the world**) feel almost the same.
- Switch the motor off and let the leg swing: now the heavy leg swings longer, and the weak-motor leg swings exactly like a healthy one.

**The idea of the whole project is already here:** a controller can hide a problem, the robot can still feel it from the inside, and *the right test movement* shows whether it is the body or the world.

## How this comes back later
Every one of the 12 motors of the final robot has a small P and D built in (`PUSH = 5.0`, `BRAKE = 0.12` in `robot/body.py`). The neural network does not decide the push. It decides the *target angle*, and P and D do the rest.
