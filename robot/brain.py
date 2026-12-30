"""Loads trained networks and lets robots use them."""
from pathlib import Path
import numpy as np
import torch
from ppo import DEVICE, Actor
from sim import BELIEF, FRAME

HERE = Path(__file__).parent
MOMENTS = 3


class Memory:
    """The last few moments that each robot felt."""

    def __init__(self, n, moments=MOMENTS):
        self.seen = np.zeros((n, moments, FRAME), np.float32)

    def add(self, now, fresh=None):
        self.seen = np.roll(self.seen, 1, axis=1)
        self.seen[:, 0] = now
        if fresh is not None:
            self.seen[fresh] = now[fresh][:, None]


def load(name):
    """A trained network, without the random noise that it used while practising."""
    saved = torch.load(HERE / "networks" / f"{name}.pt", map_location=DEVICE, weights_only=True)["actor"]
    sizes = [saved[k].shape for k in saved if k.startswith("net") and k.endswith("weight")]
    actor = Actor(sizes[0][1], sizes[-1][0], [s[0] for s in sizes[:-1]]).to(DEVICE)
    actor.load_state_dict(saved)
    return actor.eval()


def decide(actor, *inputs):
    """Puts the inputs next to each other, asks the network and returns its 12 numbers for every robot."""
    see = np.concatenate([np.asarray(x, np.float32).reshape(len(x), -1) for x in inputs], 1)
    with torch.no_grad():
        return actor(torch.as_tensor(see, device=DEVICE)).cpu().numpy()
