"""Checks for lesson 3."""
import numpy as np
import torch
from arm import collect
from network import Network, straight_line
from with_torch import learn, make, predict

torch.set_num_threads(2)


def check(name, good):
    print(f"{'ok  ' if good else 'WRONG'} {name}")
    return good


x, y = collect(1500, seed=5)
net, tiny, results = Network(seed=3), 1e-6, []
worked_out = net.slopes(x[:50], y[:50])
for name, weight, slope in zip(("weights 1", "offsets 1", "weights 2", "offsets 2"), (net.w1, net.b1, net.w2, net.b2), worked_out):
    place = tuple(np.random.default_rng(0).integers(0, s) for s in weight.shape)        # one random weight
    before = net.gap(x[:50], y[:50])
    weight[place] += tiny
    measured = (net.gap(x[:50], y[:50]) - before) / tiny                                # the slow way of lesson 2, step 3
    weight[place] -= tiny
    results.append(check(f"backpropagation gives the same slope as trying it out: {name}", abs(measured - slope[place]) < 1e-5))
twin = make()
data = torch.tensor(x[:50], dtype=torch.float32)
gaps = net.learn(x, y, rounds=40)
results += [
    check("the gap gets smaller while learning", gaps[-1] < gaps[0] / 2),
    check("the network beats a straight line on new data", net.gap(*collect(500, seed=6)) < np.mean((straight_line(x, y)(collect(500, seed=6)[0]) - collect(500, seed=6)[1]) ** 2)),
    check("the PyTorch network learns too", np.mean((predict(learn(twin, x, y, 30), x) - y) ** 2) < gaps[0]),
    check("a damaged arm really moves differently", not np.allclose(collect(50, seed=7)[1], collect(50, "motor 2 at 60%", seed=7)[1], atol=.01)),
]
print("Lesson 3 is done." if all(results) else "Not finished yet.")
