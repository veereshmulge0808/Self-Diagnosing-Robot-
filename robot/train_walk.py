"""Teaches the robot to walk.  python train_walk.py KIND [--seed 0] [--rounds 1800] [--more] [--start NETWORK]

KIND  told      meets every kind of damage and is told what is broken   (the one the robot uses)
      untold    meets the same damage but is never told                 (for comparison)
      healthy   never meets any damage                                  (for comparison)

--more    goes on from this kind's own network
--start   goes on from another network. "told --start walk_untold_2": first it learned one tough walk for everything, now it learns to listen
"""
import argparse
import json
import torch
from ppo import DEVICE, Actor, Critic, train
from practice import Walking
from sim import BELIEF

options = argparse.ArgumentParser()
options.add_argument("kind", choices=["told", "untold", "healthy"])
options.add_argument("--seed", type=int, default=0)
options.add_argument("--rounds", type=int, default=1800)
options.add_argument("--robots", type=int, default=1536)
options.add_argument("--more", action="store_true", help="go on from the saved network instead of starting from zero")
options.add_argument("--start", help="go on from this network, and learn to use the information about the damage")
options = options.parse_args()

name = f"walk_{options.kind}_{options.seed}"
ground = Walking(options.robots, seed=options.seed, damage=options.kind != "healthy", told=options.kind == "told")
say = lambda h: print(f"{name}  round {h['round']:5d}  reward {h['reward']:6.3f}  speed error {h['speed_error']:.3f} m/s  "
                      f"turn error {h['turn_error']:.2f}  falls {h['falls']:5.2f} per minute  damaged {h.get('skill', 0):.2f} (worst {h.get('weakest', 0):.2f})  {h['time'] / 60:.1f} min", flush=True)
actor = critic = None
if options.more or options.start:
    saved = torch.load(f"networks/{options.start or name}.pt", map_location=DEVICE, weights_only=True)
    see, see_all = ground.look()
    actor, critic = Actor(see.shape[1], 12).to(DEVICE), Critic(see_all.shape[1]).to(DEVICE)
    actor.load_state_dict(saved["actor"]), critic.load_state_dict(saved["critic"])
    actor.spread.data.clamp_(min=-1.2)                          # a bit more noise again, so that it tries new things
    if options.start:                                           # it never used these inputs, so their weights are still random: begin with "no effect"
        told = slice(see.shape[1] - BELIEF, see.shape[1])
        actor.net[0].weight.data[:, told] = critic.net[0].weight.data[:, told] = 0
    name += "_start" if options.start else "_more"
actor, critic, history = train(ground, options.rounds, seed=options.seed, say=say, actor=actor, critic=critic)
torch.save({"actor": actor.state_dict(), "critic": critic.state_dict()}, f"networks/{name}.pt")
json.dump(history, open(f"results/{name}.json", "w"))
