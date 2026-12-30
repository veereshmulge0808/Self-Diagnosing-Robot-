"""PPO: the learning method that teaches the robot by trial and error (reinforcement learning).

Two networks:
  actor    looks at what the robot feels and decides what to do
  critic   guesses how much reward will still come; only used during training
The loop:  1 try things out   2 see what went better than the critic expected   3 make those choices a bit more likely   4 repeat
"""
import time
import numpy as np
import torch
from torch import nn

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def layers(*sizes):
    """A plain neural network with these layer sizes."""
    parts = []
    for a, b in zip(sizes, sizes[1:]):
        parts += [nn.Linear(a, b), nn.ELU()]
    return nn.Sequential(*parts[:-1])


class Scale(nn.Module):
    """Brings every input to about the same size (average 0, spread 1), learned from the data it sees.
    Yes/no inputs stay as they are (plain). A "yes" that is rare has a tiny spread, so scaling would blow it up to 8 and it would drown everything else."""

    plain = None

    def __init__(self, size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(size))
        self.register_buffer("var", torch.ones(size))
        self.register_buffer("count", torch.tensor(1e-4))

    def learn(self, x):
        mean, var, n = x.mean(0), x.var(0, unbiased=False), len(x)
        total, gap = self.count + n, mean - self.mean
        self.var = (self.var * self.count + var * n + gap ** 2 * self.count * n / total) / total
        self.mean, self.count = self.mean + gap * n / total, total
        if self.plain is not None:
            self.mean[self.plain], self.var[self.plain] = 0, 1

    def forward(self, x):
        return ((x - self.mean) / (self.var.sqrt() + 1e-2)).clamp(-8, 8)


class Actor(nn.Module):
    """Decides. During training it adds random noise to its decision, so that it tries new things."""

    def __init__(self, inputs, outputs, hidden=(256, 128, 64), noise=1.0):
        super().__init__()
        self.scale, self.net = Scale(inputs), layers(inputs, *hidden, outputs)
        self.spread = nn.Parameter(torch.full((outputs,), float(np.log(noise))))
        with torch.no_grad():
            self.net[-1].weight *= .01

    def forward(self, x):
        return self.net(self.scale(x))

    def chances(self, x):
        return torch.distributions.Normal(self(x), self.spread.exp())


class Critic(nn.Module):
    def __init__(self, inputs, hidden=(256, 128, 64)):
        super().__init__()
        self.scale, self.net = Scale(inputs), layers(inputs, *hidden, 1)

    def forward(self, x):
        return self.net(self.scale(x)).squeeze(-1)


def train(env, rounds, horizon=24, gamma=.99, lam=.95, clip=.2, epochs=5, parts=4, entropy=.004, wanted_kl=.01, rate=1e-3,
          noise=1.0, hidden=(256, 128, 64), seed=0, say=None, every=50, actor=None, critic=None):
    """env needs: n, look() -> (what the actor sees, what the critic sees), step(action) -> (reward, finished, cut_short).
    It may also have mirrors(): how to swap left and right in what the actor sees, what the critic sees and in the action,
    and flags(): which inputs of the actor and of the critic are yes/no answers."""
    torch.manual_seed(seed)
    see, see_all = env.look()
    mirrors = [(torch.as_tensor(order, device=DEVICE), torch.as_tensor(sign, dtype=torch.float32, device=DEVICE)) for order, sign in env.mirrors()] if hasattr(env, "mirrors") else None
    actor = actor or Actor(see.shape[1], env.actions, hidden, noise).to(DEVICE)
    critic = critic or Critic(see_all.shape[1], hidden).to(DEVICE)
    if hasattr(env, "flags"):
        actor.scale.plain, critic.scale.plain = env.flags()
    weights = [*actor.parameters(), *critic.parameters()]
    learner = torch.optim.Adam(weights, lr=rate)
    history, began = [], time.time()
    tensor = lambda a: torch.as_tensor(a, dtype=torch.float32, device=DEVICE)
    for round_ in range(rounds):
        # 1. try things out
        S, C, A, L, V, R, D, earned = [], [], [], [], [], [], [], []
        with torch.no_grad():
            for _ in range(horizon):
                s, c = tensor(see), tensor(see_all)
                chances = actor.chances(s)
                action = chances.sample()
                value = critic(c)
                reward, finished, cut = env.step(action.cpu().numpy())
                see, see_all = env.look()
                # when time simply ran out, the future is not worth zero: use the critic's guess for it
                # rewards are multiplied by (1 - gamma), so the critic's guess is simply "the average reward from here on"
                R.append((1 - gamma) * tensor(reward) + gamma * value * tensor(cut))
                earned.append(float(np.mean(reward)))
                S.append(s), C.append(c), A.append(action), V.append(value), D.append(tensor(finished))
                L.append(chances.log_prob(action).sum(1))
            # 2. was it better than expected? (generalised advantage estimation)
            after, better, total = critic(tensor(see_all)), [], 0
            for t in reversed(range(horizon)):
                going = 1 - D[t]
                surprise = R[t] + gamma * after * going - V[t]
                total = surprise + gamma * lam * going * total
                better.insert(0, total)
                after = V[t]
        S, C, A, L, V, better = (torch.cat(x) for x in (S, C, A, L, V, better))
        goal = better + V
        better = (better - better.mean()) / (better.std() + 1e-8)
        if mirrors:                                             # left and right are mirror images: everything it lived through also teaches the other side
            S, C, A = (torch.cat([x, x[:, order] * sign]) for x, (order, sign) in zip((S, C, A), mirrors))
            L, better, goal = L.repeat(2), better.repeat(2), goal.repeat(2)
        with torch.no_grad():
            before = actor.chances(S)
            before_mean, before_std = before.loc, before.scale
        # 3. make good choices more likely, in small careful steps
        kls = []
        for _ in range(epochs):
            order = torch.randperm(len(S), device=DEVICE)
            for rows in order.chunk(parts):
                now = actor.chances(S[rows])
                ratio = (now.log_prob(A[rows]).sum(1) - L[rows]).exp()
                gain = torch.min(ratio * better[rows], ratio.clamp(1 - clip, 1 + clip) * better[rows]).mean()
                miss = (critic(C[rows]) - goal[rows]).pow(2).mean()
                loss = -gain + miss - entropy * now.entropy().sum(1).mean()
                learner.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(actor.parameters(), 1.0)       # no step may be too big. Separately, so that
                nn.utils.clip_grad_norm_(critic.parameters(), 1.0)      # large errors of the critic cannot drown the actor
                learner.step()
                with torch.no_grad():
                    old = torch.distributions.Normal(before_mean[rows], before_std[rows])
                    kl = torch.distributions.kl_divergence(old, now).sum(1).mean().item()
                kls.append(kl)
                if kl > 2 * wanted_kl:                          # changed too much: smaller steps
                    rate = max(rate / 1.5, 1e-5)
                elif kl < wanted_kl / 2:                        # changed very little: bigger steps
                    rate = min(rate * 1.5, 1e-3)
                for group in learner.param_groups:
                    group["lr"] = rate
        actor.scale.learn(S)
        critic.scale.learn(C)
        history.append({"round": round_, "reward": float(np.mean(earned)), "time": time.time() - began,
                        "noise": actor.spread.exp().mean().item(), "rate": rate, **getattr(env, "report", dict)()})
        if say and (round_ % every == 0 or round_ == rounds - 1):
            say(history[-1])
    return actor, critic, history
