"""Films robots that get up after a fall, at half speed.   python film_rise.py [--out ../films/8_getting_up.mp4]"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
import numpy as np
from PIL import Image, ImageDraw
from brain import Memory, decide, load
from film import Film
from film_mission import BIG, INK
from practice import REACH
from sim import ANSWERS, DEAD, LOST, Robots, belief_of

options = argparse.ArgumentParser()
options.add_argument("--out", default="../films/8_getting_up.mp4")
options = options.parse_args()
actor, film, rng = load("rise_told_0"), None, np.random.default_rng(3)
for answer, start in ((0, "on its back"), (DEAD + 1, "on its back"), (LOST + 2, "on its side")):
    # drop robots without power until one lies as we want it
    drop = Robots(200, 5 + answer)
    for i in range(drop.n):
        drop.fresh(i, blocks=False)
        drop.put(i)
        q = rng.normal(size=4)
        drop.state[i, 4:8], drop.state[i, 3] = q / np.linalg.norm(q), .3
        drop.strength(i, np.zeros(12))
    for _ in range(100):
        drop.step(np.zeros((drop.n, 12)))
    fits = drop.up < -.9 if start == "on its back" else np.abs(drop.up) < .4
    robots, memory = Robots(1, 9), Memory(1)
    robots.fresh(0, blocks=False)
    robots.state[0] = drop.state[np.where(fits)[0][0]]
    if answer:
        robots.break_it(0, answer)
    film = film or Film(options.out, robots.base)
    film.eye.lookat[:2] = robots.state[0, 1:3]
    film.eye.azimuth = 60
    belief = belief_of(answer)[None]
    robots.step(np.zeros((1, 12)))
    memory.add(robots.feel(), np.arange(1))
    for t in range(-40, 130):
        if t >= 0:                                                              # before that the picture stands still
            robots.step(REACH * decide(actor, memory.seen, belief))
            memory.add(robots.feel())
        im = Image.fromarray(film.picture(robots.state[0], robots.models[0]))
        pen = ImageDraw.Draw(im, "RGBA")
        pen.rounded_rectangle((20, 20, 760, 70), 8, fill=(255, 255, 255, 235))
        pen.text((34, 28), f"{max(t, 0) * .02:4.1f} s   {start}, {ANSWERS[answer] if answer else 'healthy'}", font=BIG, fill=INK)
        film.add(np.asarray(im))
film.close()
print("film saved:", options.out)
