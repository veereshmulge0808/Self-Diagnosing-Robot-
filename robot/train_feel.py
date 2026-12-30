"""Teaches the robot to feel what is wrong.  python train_feel.py [--rounds 14]

1. Thousands of robots walk; something breaks at a random moment; everything they feel is written down.
2. Three Namers learn to name the problem from those feelings. Three, because where they disagree the answer is less sure.
3. The Expecter learns, from healthy robots only, how the next moment should feel.
4. "Calm" is set on fresh robots, so that "85% sure" is right about 85% of the time.
No secret problem (jammed joint, cable) is ever used here.
"""
import argparse
import json
import time
import numpy as np
import torch
from torch import nn
from brain import HERE, load
from feel import FELT, HEARS, Expecter, Namer, examples
from ppo import DEVICE
from sim import BLOCKED, BODY, CAUGHT, FRAME, ICE, WORLD

options = argparse.ArgumentParser()
options.add_argument("--rounds", type=int, default=14)
options.add_argument("--groups", type=int, default=16)
options.add_argument("--walker", default="walk_told")
options = options.parse_args()
EACH, IGNORE = 1536, -100


def labels(truth, alive, breaks):
    """What the Namer should say at every moment. The first 0.3 seconds after a problem starts do not count, and neither does lying on the ground."""
    t = np.arange(truth.shape[1])[None]
    y = truth.copy()
    y[(t >= breaks[:, None]) & (t < breaks[:, None] + 15) & (truth > 0)] = IGNORE
    y[~alive] = IGNORE
    return y


def window(y, truth, when, rows, start):
    """The labels when the Namer starts to listen in the middle (at "start"): what happened before that, it can't know."""
    y = y[rows, start:].copy()
    if start:
        y[:, :15] = IGNORE
        problem = truth[rows].max(1)
        gone = (problem >= CAUGHT) & (problem < ICE) & (when["freed"][rows] < start)        # the foot was already free
        y[gone] = np.where(y[gone] == IGNORE, IGNORE, 0)
        left = (problem == BLOCKED) & (when["away"][rows] < start + 25)                     # it already stepped away from the wall
        t = np.arange(start, start + y.shape[1])[None]
        y[left] = np.where(t < when["ends"][rows][left][:, None] + 50, IGNORE, y[left])
    return y


def three_moments(heard):
    """Turns the stream of moments into the Expecter's input: this moment, the two before it, and the order."""
    now, one, two = heard[:, 2:-1, :FRAME], heard[:, 1:-2, :FRAME], heard[:, :-3, :FRAME]
    return np.concatenate([now, one, two, heard[:, 2:-1, FRAME:FRAME + 3]], 2), heard[:, 3:, :FELT]


began, walker = time.time(), load(options.walker)
data = []
for group in range(options.groups):
    heard, truth, alive, when = examples(walker, EACH, seed=100 + group)
    data.append((heard.astype(np.float16), labels(truth, alive, when["breaks"]), alive, truth, when))
    print(f"examples: {(group + 1) * EACH:,} robots, {(time.time() - began) / 60:.1f} min", flush=True)
heard = torch.from_numpy(np.concatenate([d[0] for d in data]))
y = np.concatenate([d[1] for d in data])
alive = np.concatenate([d[2] for d in data])
truth = np.concatenate([d[3] for d in data])
when = {k: np.concatenate([d[4][k] for d in data]) for k in data[0][4]}
del data
new_heard, new_truth, new_alive, new_when = examples(walker, EACH, seed=900)          # fresh robots, for the calm and for the score
new_y = labels(new_truth, new_alive, new_when["breaks"])
history = []


def right(chances, y):
    """Share of right answers: the exact name, and only fine / me / world."""
    side = np.stack([chances[..., 0], chances[..., BODY].sum(-1), chances[..., WORLD].sum(-1)], -1).argmax(-1)
    true_side = np.where(y == 0, 0, np.where(y < WORLD.start, 1, 2))
    ok = y != IGNORE
    return np.mean(chances.argmax(-1)[ok] == y[ok]), np.mean(side[ok] == true_side[ok])


for member in range(3):
    torch.manual_seed(member)
    chance = np.random.default_rng(member)
    net = Namer().to(DEVICE)
    net.scale.learn(heard[:1024].float().reshape(-1, HEARS).to(DEVICE))
    learner = torch.optim.Adam(net.parameters(), lr=2e-3)
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(learner, options.rounds * (len(heard) // 256 + 1))
    for round_ in range(options.rounds):
        total = 0
        for rows in torch.randperm(len(heard)).split(256):
            start = 0 if chance.random() < .5 else int(chance.integers(1, 250))             # half of the time it starts to listen in the middle of a walk
            out, _ = net(heard[rows, start:].float().to(DEVICE))
            goal = torch.from_numpy(window(y, truth, when, rows.numpy(), start)).to(DEVICE)
            loss = nn.functional.cross_entropy(out.flatten(0, 1), goal.flatten(), ignore_index=IGNORE, label_smoothing=.02)
            learner.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            learner.step()
            slower.step()
            total += loss.item() * len(rows) / len(heard)
        with torch.no_grad():
            out = torch.cat([net(torch.from_numpy(part).to(DEVICE))[0].cpu() for part in np.array_split(new_heard, 6)])
        name, side = right(out.softmax(-1).numpy(), new_y)
        history.append(dict(member=member, round=round_, loss=total, name=float(name), side=float(side)))
        print(f"namer {member}  round {round_:3d}  loss {total:.3f}  new robots: right name {name:.1%}, right side {side:.1%}  {(time.time() - began) / 60:.1f} min", flush=True)
    # honest percentages: divide the outputs by one number, chosen so that the sureness fits how often it is right
    flat, goal = out.flatten(0, 1), torch.from_numpy(new_y).flatten()
    keep = goal != IGNORE
    tries = torch.linspace(.6, 3, 49)
    net.calm = tries[int(np.argmin([nn.functional.cross_entropy(flat[keep] / c, goal[keep]).item() for c in tries]))].to(DEVICE)
    torch.save(net.state_dict(), HERE / "networks" / f"namer_{member}.pt")
    print(f"namer {member}: calm {net.calm.item():.2f}", flush=True)

# the Expecter: only moments at which everything was fine
x, goal, good = [], [], []
for i in range(0, len(heard), 1536):
    a, b = three_moments(heard[i:i + 1536].numpy())
    ok = (truth[i:i + 1536, 3:] == 0) & alive[i:i + 1536, 3:]
    ok[:, :10] = False
    pick = np.random.default_rng(i).random(ok.shape) < .35
    x.append(a[ok & pick]), goal.append(b[ok & pick])
x, goal = torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(goal))
print(f"expecter: {len(x):,} healthy moments", flush=True)
net = Expecter().to(DEVICE)
net.scale.learn(x[:200000].float().to(DEVICE))
change = (goal[:200000].float() - x[:200000, :FELT].float()).std(0).to(DEVICE)
learner = torch.optim.Adam(net.parameters(), lr=1e-3)
rounds = 12
slower = torch.optim.lr_scheduler.CosineAnnealingLR(learner, rounds * (len(x) // 4096 + 1))
for round_ in range(rounds):
    total = 0
    for rows in torch.randperm(len(x)).split(4096):
        a, b = x[rows].float().to(DEVICE), goal[rows].float().to(DEVICE)
        loss = (((net(a) - b) / change) ** 2).mean()
        learner.zero_grad()
        loss.backward()
        learner.step()
        slower.step()
        total += loss.item() * len(rows) / len(x)
    print(f"expecter  round {round_:2d}  error {total:.3f} (1 = always guessing the average change)  {(time.time() - began) / 60:.1f} min", flush=True)
a, b = three_moments(new_heard)
ok = (new_truth[:, 3:] == 0) & new_alive[:, 3:]
with torch.no_grad():
    a, b = torch.from_numpy(a[ok]).to(DEVICE), torch.from_numpy(b[ok]).to(DEVICE)
    net.size = (net(a) - b).pow(2).mean(0).sqrt()
torch.save(net.state_dict(), HERE / "networks" / "expecter.pt")
json.dump(history, open(HERE / "results" / "feel.json", "w"))
