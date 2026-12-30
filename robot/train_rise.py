"""Teaches the robot to get up after a fall.  python train_rise.py KIND [--seed 0] [--rounds 1000]

KIND  told      meets every kind of damage and usually knows what is broken   (the one the robot uses)
      healthy   never meets any damage                                        (for comparison)
"""
import argparse
import json
import torch
from ppo import DEVICE, Actor, Critic, train
from practice import Rising

options = argparse.ArgumentParser()
options.add_argument("kind", choices=["told", "healthy"])
options.add_argument("--seed", type=int, default=0)
options.add_argument("--rounds", type=int, default=1800)
options.add_argument("--robots", type=int, default=1536)
options.add_argument("--more", action="store_true", help="go on from the saved network instead of starting from zero")
options = options.parse_args()

name = f"rise_{options.kind}_{options.seed}"
ground = Rising(options.robots, seed=options.seed, damage=options.kind != "healthy", told=options.kind == "told")
say = lambda h: print(f"{name}  round {h['round']:5d}  reward {h['reward']:6.3f}  standing at the end {h.get('stood_up', 0):4.0%}  {h['time'] / 60:.1f} min", flush=True)
actor = critic = None
if options.more:                                                # a bit more noise again, so that it tries new things
    saved = torch.load(f"networks/{name}.pt", map_location=DEVICE, weights_only=True)
    see, see_all = ground.look()
    actor, critic, ground.strict = Actor(see.shape[1], 12).to(DEVICE), Critic(see_all.shape[1]).to(DEVICE), 1.0
    actor.load_state_dict(saved["actor"]), critic.load_state_dict(saved["critic"])
    actor.spread.data.clamp_(min=-1.4)
    name += "_more"
actor, critic, history = train(ground, options.rounds, seed=options.seed, say=say,
                               noise=.8, entropy=.003, wanted_kl=.015, horizon=32, actor=actor, critic=critic)
torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, f"networks/{name}.pt")
json.dump(history, open(f"results/{name}.json", "w"))
