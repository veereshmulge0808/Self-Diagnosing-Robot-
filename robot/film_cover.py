"""Takes the cover picture of the guide: the robot in the building, large and without text.   (python film_cover.py)"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from film import Film
from film_mission import number_of
from mission import World

WIDTH, HEIGHT = 2100, 1280


def take(moment, turned, distance, elevation, out):
    """moment: seconds after the start. turned: degrees between the camera and the direction in which the robot walks."""
    world = World([number_of("path blocked")], [1005], "full", seed=0)
    while world.time < moment:
        world.step()
    model = world.robots.models[0]
    for m in (world.robots.base, model):
        m.vis.global_.offwidth, m.vis.global_.offheight = WIDTH, HEIGHT
        m.vis.quality.shadowsize = 8192
    film = Film(None, world.robots.base, WIDTH, HEIGHT)
    film.eye.distance, film.eye.elevation = distance, elevation
    film.eye.azimuth = np.degrees(world.robots.heading[0]) + turned
    film.eye.lookat[2] = .06
    Image.fromarray(film.picture(world.robots.state[0], model, follow=1)).save(out, quality=90)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        take(*map(float, sys.argv[1:5]), sys.argv[5])               # try another view
    else:
        take(38, -140, 1.0, -21, Path(__file__).parent.parent / "guide" / "cover.jpg")
