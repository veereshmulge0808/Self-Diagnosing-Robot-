"""The same network in PyTorch. PyTorch works out all the slopes by itself, so bigger networks are no extra work."""
import torch
from torch import nn


def make(seed=0, hidden=64):
    torch.manual_seed(seed)
    return nn.Sequential(nn.Linear(6, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, 2))


def learn(network, x, y, rounds=150, rate=.003, batch=64):
    x, y = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    learner = torch.optim.Adam(network.parameters(), lr=rate)               # Adam: gradient descent that picks a good step size for every weight
    slower = torch.optim.lr_scheduler.CosineAnnealingLR(learner, rounds)    # big steps first, small steps at the end
    for _ in range(rounds):
        for rows in torch.randperm(len(x)).split(batch):
            gap = ((network(x[rows]) - y[rows]) ** 2).mean()
            learner.zero_grad()
            gap.backward()                                                  # backpropagation, done by PyTorch
            learner.step()
        slower.step()
    return network


def predict(network, x):
    with torch.no_grad():
        return network(torch.tensor(x, dtype=torch.float32)).numpy()


def team(x, y, size=5):
    """Five networks that learn the same thing but start differently. Where they disagree, none of them really knows."""
    return [learn(make(seed), x, y) for seed in range(size)]
