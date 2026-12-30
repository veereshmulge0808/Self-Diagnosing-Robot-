"""Films one mission, with the robot's thoughts on the screen.

python film_mission.py "dead back left knee motor" --building 1003 --out ../films/dead_knee.mp4
python film_mission.py "path blocked"              any name from the list of answers, or "nothing", "jammed ..." or "cable pulling back"
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import argparse
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from building import HIGH, ROOM, SQUARE, WIDE
from film import Film
from mission import BATTERY, World, answer_name
from sim import ANSWERS, BODY, CABLE, JAMMED, WORLD

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans{}.ttf"
SMALL, NORMAL, BIG = ImageFont.truetype(FONT.format(""), 17), ImageFont.truetype(FONT.format(""), 21), ImageFont.truetype(FONT.format("-Bold"), 25)
INK, GREY, BLUE, ORANGE, GREEN, RED = (30, 30, 35), (120, 120, 128), (37, 125, 224), (240, 110, 45), (0, 150, 110), (215, 60, 50)
DOING = {"go": "walking", "test": "testing: backing up", "rise": "getting up", "shake": "shaking itself free", "free": "freeing itself", "back": "stuck, backing up", "done": "home"}


def number_of(name):
    names = {answer_name(a): a for a in [*range(len(ANSWERS)), *range(JAMMED, JAMMED + 12), CABLE]}
    return names[name]


def wrap(text, font, width, pen):
    lines, line = [], ""
    for word in text.split():
        if pen.textlength(f"{line} {word}", font=font) > width and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


class Screen:
    """Draws the map, the thoughts and the words on top of the picture."""

    def __init__(self, world):
        self.world, self.scale = world, 300 / (WIDE * ROOM)
        m = world.minds[0].map
        shade = np.full((*m.shape, 3), 255, np.uint8)
        shade[m.rough > 0] = (226, 214, 196)
        self.paper = shade

    def spot(self, point, corner):
        return corner[0] + point[0] * self.scale, corner[1] + (HIGH * ROOM - point[1]) * self.scale

    def draw(self, image, truth_shown=True):
        w, mind = self.world, self.world.minds[0]
        im = Image.fromarray(image)
        pen = ImageDraw.Draw(im, "RGBA")
        width, height = im.size
        # the map
        corner = width - 320, 20
        size = round(WIDE * ROOM * self.scale), round(HIGH * ROOM * self.scale)
        pen.rounded_rectangle((corner[0] - 8, corner[1] - 8, corner[0] + size[0] + 8, corner[1] + size[1] + 8), 8, fill=(255, 255, 255, 235))
        paper = self.paper.copy()
        paper[mind.map.extra >= 20] = (250, 180, 160)
        im.paste(Image.fromarray(paper.transpose(1, 0, 2)[::-1]).resize(size, Image.NEAREST), corner)
        for x, y, a, b in w.buildings[0].wall_pieces():
            pen.rectangle((*self.spot((x - a, y + b), corner), *self.spot((x + a, y - b), corner)), fill=(90, 90, 98, 255))
        if mind.route is not None and len(mind.route) > 1:
            pen.line([self.spot(p, corner) for p in mind.route], fill=(*BLUE, 255), width=3)
        for place, color in ((mind.home, GREEN), (mind.target, RED)):
            x, y = self.spot(place, corner)
            pen.ellipse((x - 7, y - 7, x + 7, y + 7), fill=(*color, 255))
        p, a = w.robots.place[0], w.robots.heading[0]
        tip = lambda angle, far: self.spot(p[:2] + far * np.array([np.cos(a + angle), np.sin(a + angle)]), corner)
        pen.polygon([tip(0, .3), tip(2.5, .24), tip(-2.5, .24)], fill=(*ORANGE, 255))
        # what it feels
        top = corner[1] + size[1] + 26
        if w.feeling:
            pen.rounded_rectangle((corner[0] - 8, top - 8, corner[0] + size[0] + 8, top + 138), 8, fill=(255, 255, 255, 235))
            c = mind.chances
            for i, (name, value, color) in enumerate((("fine", c[0], GREEN), ("me", c[BODY].sum(), ORANGE), ("the world", c[WORLD].sum(), BLUE))):
                y = top + 4 + i * 28
                pen.text((corner[0], y), name, font=SMALL, fill=INK)
                pen.rounded_rectangle((corner[0] + 92, y + 3, corner[0] + 245, y + 18), 4, fill=(232, 232, 236, 255))
                if value > .02:
                    pen.rounded_rectangle((corner[0] + 92, y + 3, corner[0] + 92 + max(8, 153 * value), y + 18), 4, fill=(*color, 255))
                pen.text((corner[0] + 252, y), f"{value:.0%}", font=SMALL, fill=INK)
            pen.text((corner[0], top + 92), f"surprise {mind.odd:.1f}  (1 = normal)", font=SMALL, fill=RED if mind.odd > 3 else GREY)
        # what really happens (only the viewer knows)
        pen.rounded_rectangle((20, 20, 610, 92), 8, fill=(255, 255, 255, 235))
        pen.text((34, 28), f"{w.time:5.1f} s   {DOING[mind.state]}", font=BIG, fill=INK)
        if w.happened[0] >= 0:
            pen.text((34, 62), f"Hidden from the robot: {answer_name(w.problems[0])}", font=NORMAL, fill=RED)
        else:
            pen.text((34, 62), "Everything is fine so far", font=NORMAL, fill=GREY)
        # what it says
        if mind.log and (w.time - mind.log[-1][0] < 7 or mind.state == "done"):
            lines = wrap(mind.log[-1][1], BIG, width - 160, pen)
            box = height - 40 - 34 * len(lines)
            pen.rounded_rectangle((40, box - 14, width - 40, height - 24), 10, fill=(255, 255, 255, 240))
            for i, line in enumerate(lines):
                pen.text((64, box + 34 * i), line, font=BIG, fill=INK)
        return np.asarray(im)


def record(problem, building, out, system="full", seed=0, faster=1, base=None, before=None, after=100, film=None, rubble=1):
    """Runs one mission and writes the film. before: start filming this many seconds before the problem starts (None = from the beginning)."""
    world = World([problem], [building], system, seed=seed, base=base, rubble=rubble)
    screen, own = Screen(world), film is None
    film = film or Film(out, world.robots.base, fps=50)                      # 50 pictures per second: with fewer, the legs seem to jump
    film.eye.lookat[:2] = world.robots.place[0, :2]
    film.eye.distance, film.eye.elevation = 1.45, -42
    turn, end = world.robots.heading[0], None
    waiting = []
    while world.time < BATTERY:
        world.step()
        turn += .006 * ((world.robots.heading[0] - turn + np.pi) % (2 * np.pi) - np.pi)        # the camera slowly follows from behind
        if world.moment % faster == 0:
            film.eye.azimuth = np.degrees(turn)
            if before is None or world.happened[0] >= 0:
                film.add(screen.draw(film.picture(world.robots.state[0], world.robots.models[0], .02 * faster)))
            elif world.walked[0] > world.happens[0] - before * .4:
                film.add(screen.draw(film.picture(world.robots.state[0], world.robots.models[0], .02 * faster)))
            else:
                film.eye.lookat[:2] = world.robots.place[0, :2]
        if world.over[0]:
            end = end or world.time
            if world.time > end + 3:
                break
    if own:
        film.close()
    return world.result(0)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("problem")
    options.add_argument("--building", type=int, default=1003)
    options.add_argument("--system", default="full")
    options.add_argument("--seed", type=int, default=0)
    options.add_argument("--faster", type=int, default=1, help="1 = real speed. Faster looks hectic: a robot this small takes 3 to 6 steps per second")
    options.add_argument("--rubble", type=float, default=1, help="3 = the hard building")
    options.add_argument("--out", default="mission.mp4")
    options = options.parse_args()
    Path(options.out).parent.mkdir(exist_ok=True)
    result = record(number_of(options.problem), options.building, options.out, options.system, options.seed, options.faster, rubble=options.rubble)
    for time, text in result["log"]:
        print(f"{time:6.1f} s  {text}")
    print("film saved:", options.out)
