"""The whole mission: walk into a collapsed building, reach the target, notice when something goes wrong, work out whether it is
"me or the world", react in the right way, get home and report.

World   the building, its hidden problems and the clock. It knows the truth.
Mind    one robot's decisions. It only knows its map, its rough position and what its networks tell it.
"""
import numpy as np
from body import make_body
from brain import Memory, decide, load
from building import HIGH, ROOM, RUBBLE, WALLS, WIDE, Building, Map
from feel import Feeling, Trap
from sim import ANSWERS, BELIEF, BLOCKED, BODY, CABLE, CAUGHT, ICE, JAMMED, MOTORS, WORLD, Robots, belief_of, resize
from practice import REACH

BATTERY = 240                                   # seconds; after that the mission is over
CLOSE = .25                                     # metres: this near counts as "arrived"
THINK = 5                                       # the mind decides once every 5 moments: 10 times a second
SURE = .5                                       # below this the robot says "I don't know what it is"
SITTING = .13                                   # metres: a trunk that stays lower than this is not walking (standing is 0.17)
ESCAPES = [(-.3, 0, 0), (-.1, .2, 0), (-.1, -.2, 0), (.45, 0, 0)]                     # stuck at the same place again: try another direction (back, left, right, forward)
STRANGE = 3.0                                   # surprise above this is an alarm (1 = normal)

# Which parts each kind of robot has. The first is ours, the others are for comparison.
SYSTEMS = {
    "full": dict(walker="walk_told", feels=True, tests=True),
    "no back-up test": dict(walker="walk_told", feels=True, tests=False),
    "alarm only": dict(walker="walk_told", feels=True, tests=False, names=False),
    "told the truth": dict(walker="walk_told", feels=False, tests=False, truth=True),
    "tough, never asks": dict(walker="walk_untold", feels=False, tests=False),
    "simple": dict(walker="walk_healthy", feels=False, tests=False),
}


def answer_name(answer):
    if answer >= CABLE:
        return "cable pulling back"
    return f"jammed {MOTORS[answer - JAMMED]} joint" if answer >= JAMMED else ANSWERS[answer]


def side_of(answer):
    if answer == 0:
        return "fine"
    return "me" if answer < WORLD.start or JAMMED <= answer < CABLE else "world"


def shake(time, phases):
    """All 12 motors swing, each with its own timing."""
    return 2.5 * np.sin(9 * time + phases)


class Mind:
    def __init__(self, building, system, rng):
        self.building, self.map, self.system, self.rng = building, Map(building), system, rng
        self.home, self.target = building.middle(building.home), building.middle(building.target)
        self.goal, self.heading_home, self.careful, self.avoid = self.target, False, False, False        # avoid: it got stuck in rubble before
        self.belief, self.state, self.since = np.zeros(BELIEF, np.float32), "go", 0.0
        self.order, self.log, self.time = np.zeros(3, np.float32), [], 0.0
        self.chances, self.odd, self.worry = np.eye(len(ANSWERS))[0], 1.0, 0.0
        self.quiet_until, self.falls, self.doubt, self.false_alarms = 2.0, 0, 0.0, 0
        self.answer = self.sure = self.side = None                              # the newest finding
        self.found, self.unsure = [], 0                                         # all findings, for the report
        self.shares = None
        self.reached = self.arrived = self.forget = False
        self.track, self.turning, self.trick, self.spot = [], [], 0, None
        self.still, self.stuck_at, self.tries = [], np.full(2, 99.0), 0         # for noticing that it is stuck, and for getting out
        self.route = self.map.route(self.home, self.goal)

    def say(self, text):
        self.log.append((round(self.time, 1), text))

    def switch(self, state):
        self.state, self.since = state, self.time

    def find_way(self):
        self.route = self.map.route(self.here, self.goal, self.careful or self.avoid)

    def replan(self):
        self.find_way()
        if self.route is None and not self.heading_home:
            self.say("No way to the target any more. Going home.")
            self.turn_home()
        if self.route is None:                                                  # locked in by its own marks: forget them and try again
            self.map.extra[:] = 0
            self.find_way()

    def turn_home(self):
        self.goal, self.heading_home = self.home, True
        self.find_way()

    # ---- ten times a second ------------------------------------------------------------------------
    def think(self, time, here, way, up, high, chances=None, odd=1.0, truth=None):
        """here, way: rough position and heading.  up, high: am I upright?  chances, odd: what the feeling networks say."""
        self.time, self.here, self.way = time, here, way
        if chances is not None:
            self.chances, self.odd = .7 * self.chances + .3 * chances, odd
        waited = time - self.since
        if self.state not in ("rise", "shake") and (up < .4 or high < .06):
            self.falls += 1
            self.say("I fell. Getting up.")
            self.switch("rise")
        elif self.state == "go" and self.sagging(high):
            self.say("I am sitting down instead of walking. Getting up.")
            self.switch("rise")
        elif self.state == "rise":
            if up > .9 and high > SITTING:
                self.steady += .1
                if self.steady > .6:
                    self.say("I am standing again.")
                    self.calm_down(1.0)
                    self.replan()
                    self.switch("go")
                    self.low = 0.0
            else:
                self.steady = 0.0
                if waited > 6:                                                  # leaning on a wall, for example: shake yourself free and try again
                    self.phases = self.rng.uniform(0, 2 * np.pi, 12)
                    self.switch("shake")
        elif self.state == "shake":
            if waited > 1:
                self.switch("rise")
        elif self.state == "go":
            self.go(truth)
        elif self.state == "test":                                              # stop, then back away the way we came
            self.order[:] = (0, 0, 0) if waited < .3 else (-.25, 0, 0)
            if waited > 2.5:
                self.conclude()
        elif self.state == "free":                                              # pull the caught foot back out
            self.order[:] = -.35, 0, 0
            if np.linalg.norm(here - self.spot) > .13 or waited > 5:
                self.calm_down(1.5)
                self.replan()
                self.switch("go")
        elif self.state == "back":                                              # stuck: the simple rule that every robot has
            self.order[:] = ESCAPES[self.tries % 4]
            moved = np.linalg.norm(here - self.stuck_at)
            if moved > .3 or waited > 3:
                self.replan()
                self.switch("go")
                if moved < .1:                                                  # its legs hang between the blocks
                    self.phases = self.rng.uniform(0, 2 * np.pi, 12)
                    self.switch("shake")
        if self.state in ("rise", "shake"):
            self.order[:] = 0

    steady = low = 0.0

    def sagging(self, high):
        """The trunk stays too low for 2 seconds: some damaged robots sit down on their back legs, and the walking network can't get out of that."""
        self.low = self.low + .1 if high < SITTING else 0.0
        return self.low > 2

    def calm_down(self, seconds):
        """The problem is dealt with: listen again from zero."""
        self.forget, self.worry, self.quiet_until = True, 0.0, self.time + seconds
        self.chances, self.track, self.still = np.eye(len(ANSWERS))[0], [], []

    def go(self, truth):
        if np.linalg.norm(self.here - self.goal) < CLOSE:
            if self.heading_home:
                self.arrived = True
                self.say("I am home. " + self.report())
                self.switch("done")
                self.order[:] = 0
                return
            self.reached = True
            self.say("Target reached. Going home.")
            self.turn_home()
        self.follow()
        if truth is not None and self.answer is None:                           # only for the robot that is told the truth
            self.shares, self.answer, self.sure, self.side, self.spot, self.spot_way = None, int(truth), 1.0, side_of(truth), self.here, self.way
            self.react()
            return
        if self.system["feels"] and self.time > self.quiet_until:
            self.notice()
        if self.state == "go" and np.abs(self.order).max() > .1:                # is it stuck?
            self.still.append((*self.here, self.way))
            if self.order[0] > .15:
                self.track.append(self.here)
            no_way = len(self.track) > 50 and np.ptp(self.track[-50:], axis=0).max() < .1       # wants to walk but has not moved for 5 seconds
            last = np.array(self.still[-80:])
            no_turn = len(last) == 80 and np.ptp(last[:, :2], axis=0).max() < .1 and np.ptp(np.unwrap(last[:, 2])) < .5      # can't even turn, for 8 seconds
            if no_way or no_turn:
                self.say("I am not getting anywhere. Trying another way.")
                self.map.mark(self.here + .33 * np.array([np.cos(self.way), np.sin(self.way)]), .28, 30)
                self.tries = self.tries + 1 if np.linalg.norm(self.here - self.stuck_at) < .3 else 0
                self.track, self.still, self.stuck_at = [], [], self.here
                self.avoid |= self.map.rubble_near(self.here)                   # this rubble is too high for me: from now on I walk around rubble
                self.switch("back")

    def follow(self):
        """Walks along the route: look at a point 30 cm further on, turn towards it."""
        if self.route is None:
            self.order[:] = 0
            return
        gaps = np.linalg.norm(self.route - self.here, axis=1)
        nearest = int(gaps.argmin())
        ahead = nearest
        while ahead + 1 < len(self.route) and gaps[ahead] < .3:
            ahead += 1
        to = self.route[ahead] - self.here
        off = (np.arctan2(to[1], to[0]) - self.way + np.pi) % (2 * np.pi) - np.pi
        speed, turn = .3 if self.careful else .45, np.clip(2.5 * off, -1.2, 1.2)
        self.order[:] = speed * max(0, np.cos(off)) ** 3, 0, turn
        # a damaged robot sometimes can't turn on the spot. If it tries for 2.5 seconds without success, it walks a bow instead, or turns the other way round
        if abs(off) < .9:
            self.turning, self.trick = [], 0
        else:
            self.turning.append(self.way)
            if len(self.turning) > 25:
                if np.ptp(np.unwrap(self.turning[-25:])) < .3:
                    self.trick, self.turning = self.trick % 3 + 1, []
            if self.trick:
                self.order[:] = {1: (.2, 0, turn), 2: (-.2, 0, turn), 3: (.1, 0, -turn)}[self.trick]
        if gaps[nearest] > .5:
            self.replan()

    def notice(self):
        """Is something wrong?"""
        if self.answer is not None and self.side == "me":                       # already knows about a damage: is another answer much better?
            best = int(self.chances[BODY].argmax()) + BODY.start
            self.doubt = self.doubt + .1 if best != self.answer and self.chances[best] > .8 else 0
            if self.doubt > 1.0:
                self.answer, self.sure, self.belief = best, float(self.chances[best]), belief_of(best)
                self.found = [f for f in self.found if f["side"] != "me"] + [dict(side="me", answer=best, sure=self.sure, times=[round(self.time, 1)])]
                self.say(f"I changed my mind: {answer_name(best)}, {self.sure:.0%} sure.")
                self.doubt = 0
            return
        if self.side == "unknown":
            return
        slippery = any(f["answer"] == ICE for f in self.found)                  # it already knows about the ice: feeling it again is no news
        fine = self.chances[0] + (self.chances[ICE] if slippery else 0)
        alarm = fine < .35 or (self.odd > STRANGE and not slippery)
        self.worry = self.worry + .1 if alarm else max(0, self.worry - .1)
        if self.worry > .45:
            self.spot, self.spot_way, self.worry = self.here, self.way, 0.0
            self.say("Something is wrong." + (" I back up to find out what." if self.system["tests"] else ""))
            if self.system["tests"]:
                self.switch("test")
            else:
                self.conclude()

    def conclude(self):
        """Me, the world, nothing, or I don't know?"""
        if not self.system.get("names", True):                                  # for comparison: it only knows THAT something is wrong
            self.side = "unknown"
            self.found.append(dict(side="unknown", answer=0, sure=0.0, times=[round(self.time, 1)]))
            self.careful = True
            self.say("Something is wrong. I go home.")
            self.turn_home()
            self.calm_down(1.5)
            return
        p = self.chances
        self.shares = {"fine": float(p[0]), "me": float(p[BODY].sum()), "world": float(p[WORLD].sum())}
        side = max(self.shares, key=self.shares.get)
        self.unsure += p.max() < SURE
        if self.odd < STRANGE and (side == "fine" or (p.max() < SURE and self.unsure < 3)):     # only when it stays unsure three times it gives up
            self.say(f"False alarm, everything feels normal again ({p[0]:.0%} sure)." if side == "fine" else f"I am not sure (best guess: {answer_name(int(p.argmax()))}, {p.max():.0%}). I walk on and keep listening.")
            self.false_alarms += 1
            self.calm_down(min(2.0 ** self.false_alarms, 30))                   # after every false alarm it stays calm twice as long
            self.replan()
            self.switch("go")
            return
        part = {"fine": slice(0, 1), "me": BODY, "world": WORLD}[side]
        best = int(p[part].argmax()) + part.start
        self.answer, self.sure, self.side = best, float(p[best]), side
        if self.sure < SURE or side == "fine":
            self.side = "unknown"
        self.react()

    def react(self):
        """The right reaction to each kind of problem."""
        ahead = self.spot + .33 * np.array([np.cos(self.spot_way), np.sin(self.spot_way)])
        known = answer_name(self.answer)
        again = [f for f in self.found if f["answer"] == self.answer and f["side"] == self.side]
        if again:
            again[0]["times"].append(round(self.time, 1))
        else:
            self.found.append(dict(side=self.side, answer=int(self.answer), sure=self.sure, times=[round(self.time, 1)]))
        if self.side == "me":
            self.belief, self.careful = belief_of(self.answer), True
            self.say(f"It is me: {known}, {self.sure:.0%} sure. I go home the smoothest way.")
            self.turn_home()
        elif self.side == "unknown":
            self.careful = True
            guess = max(self.shares, key=self.shares.get)
            self.say(f"Something is wrong and I don't know what. Best guess: {known}, only {self.sure:.0%} sure. I go home carefully.")
            if guess == "world":
                self.map.mark(ahead, .28, 30)
            self.turn_home()
        elif self.answer == BLOCKED:
            self.say(f"It is the world: path blocked, {self.sure:.0%} sure. I look for another way.")
            self.map.mark(ahead, .28, 200)
            self.replan()
        elif self.answer == ICE:
            self.say(f"It is the world: slippery floor, {self.sure:.0%} sure. I go on slowly.")
            self.map.mark(ahead, .35, 3)
            self.careful = True
            self.replan()
        elif self.answer < ICE:
            self.say(f"It is the world: {known}, {self.sure:.0%} sure. I pull it back out.")
            self.map.mark(ahead, .12, 60)
            self.switch("free")
            return
        else:                                                                   # the cable (only the robot that is told the truth gets here)
            self.say("It is the world: a cable pulls me back. I step back to loosen it.")
            self.switch("free")
            return
        self.calm_down(1.5)
        self.switch("go")

    def report(self):
        if not self.found:
            return "Nothing special happened."
        words = {"me": "my body", "world": "the world around me", "unknown": "I don't know what it was. Best guess"}
        return "Report: " + "; ".join(f"{words[f['side']]}: {answer_name(f['answer'])} ({f['sure']:.0%} sure)" for f in self.found) + "."


def extra_things():
    pieces = "".join(f'<geom name="piece{i}" type="box" size=".03 .4 .15" pos="{i} 55 .15" rgba=".83 .81 .78 1"/>\n' for i in range(WALLS))
    signs = "".join(f'<geom name="{name}" type="cylinder" size=".16 .001" pos="0 60 .001" contype="0" conaffinity="0" rgba="{color}"/>\n'
                    for name, color in (("home", ".2 .65 .35 .8"), ("goal", ".9 .3 .25 .8")))
    return pieces + signs


class World:
    """Many missions at once. problems[i] happens to robot i somewhere on its way to the target."""

    def __init__(self, problems, buildings, system="full", seed=0, base=None, systems=None, rubble=1.0):
        self.n, self.system, self.name = len(problems), {**(systems or SYSTEMS)[system]}, system
        self.rng = np.random.default_rng(seed)
        self.robots = Robots(self.n, seed, base or make_body(rubble=RUBBLE, extra=extra_things()))
        self.robots.blocks, self.rubble = [], rubble                            # rubble 1 = up to 2.8 cm high, as in the practice. 2 = twice as high
        self.problems, self.buildings = list(problems), [Building(b) for b in buildings]
        self.minds = [Mind(b, self.system, self.rng) for b in self.buildings]
        self.happens = np.zeros(self.n)                                         # after how many metres it goes wrong
        self.walked, self.last = np.zeros(self.n), np.zeros((self.n, 2))
        self.happened, self.time, self.moment = np.full(self.n, -1.0), 0.0, 0
        self.trap, self.trap_place = Trap(self.n), np.full((self.n, 2), 99.0)
        self.over, self.on_ice = np.zeros(self.n, bool), np.zeros(self.n)        # on_ice: seconds on the slippery floor
        self.drift = self.rng.normal(0, .015, (self.n, 3))                      # the robot knows its position only roughly
        self.walker, self.riser = load(self.system["walker"]), load(self.system.get("riser", "rise_told_0"))
        self.feeling = Feeling(self.n) if self.system["feels"] else None
        self.chances, self.odd = None, np.ones(self.n)
        for i in range(self.n):
            self.set_up(i)
        self.robots.step(np.zeros((self.n, 12)))
        self.memory = Memory(self.n)
        self.memory.add(self.robots.feel(), np.arange(self.n))

    def set_up(self, i):
        r, m, b = self.robots, self.robots.models[i], self.buildings[i]
        r.fresh(i, slope=2, blocks=False)
        for k, (x, y, a, c) in enumerate(b.wall_pieces()[:WALLS]):
            g = m.geom(f"piece{k}").id
            m.geom_pos[g] = x, y, .15
            resize(m, g, (a, c, .15))
        for k, (x, y, top, angle) in enumerate(b.blocks):
            g = m.geom(f"block{k}").id
            thick = .02 * self.rubble
            resize(m, g, (.06, .06, thick))
            m.geom_pos[g], m.geom_quat[g] = (x, y, top * self.rubble - thick), (np.cos(angle), 0, 0, np.sin(angle))
        for name, place in (("home", b.home), ("goal", b.target)):
            m.geom(name).pos[:2] = b.middle(place)
        route = self.minds[i].route
        first = route[min(4, len(route) - 1)] - route[0]
        r.put(i, *b.middle(b.home), heading=np.arctan2(first[1], first[0]), wobble=.3)
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        self.happens[i] = self.rng.uniform(.15, .8) * length
        self.last[i] = r.place[i, :2]

    def go_wrong(self, i):
        """The hidden problem starts."""
        r, problem = self.robots, self.problems[i]
        way = r.ahead(i)
        if problem == BLOCKED:                                                  # something fell across the path
            test = Map(self.buildings[i])
            test.put_wall(r.place[i, :2] + .42 * way, way, .36, .04)
            if test.route(r.place[i, :2], self.minds[i].target) is None or test.route(r.place[i, :2], self.minds[i].home) is None:
                return                                                          # that would lock the robot in: wait for a better place
            m = r.models[i]
            resize(m, r.wall, (.04, .36, .12))
            r.block(i, .42)
            m.geom_pos[r.wall, 2] = .12
            r.answer[i] = BLOCKED
        elif problem == ICE:
            m = r.models[i]
            m.geom_pos[r.ice] = *(r.place[i, :2] + .5 * way), -.001
            resize(m, r.ice, (.36, .36, .002))
            m.geom_friction[r.ice, 0] = self.rng.uniform(.05, .12)
            r.answer[i] = ICE
        elif CAUGHT <= problem < ICE:                                           # a foot that is on the ground right now gets caught
            feet = [f for f in np.where(r.touched[i])[0]]
            if not feet:
                return
            foot = feet[self.rng.integers(len(feet))]
            r.break_it(i, CAUGHT + foot)
            self.problems[i] = CAUGHT + foot
            self.trap.catch(r, i)
        elif problem:
            r.break_it(i, problem)
            self.trap.catch(r, i)
        self.happened[i] = self.time

    def let_go(self, i):
        """World problems end when the robot does the right thing."""
        r, m = self.robots, self.robots.models[i]
        if CAUGHT <= self.problems[i] < ICE and m.eq_active0.any() and self.trap.check(r, i):
            m.eq_active0[:] = 0
        if self.problems[i] == CABLE and m.tendon_stiffness[0] > 0:
            tail = r.place[i, :2] - .15 * r.ahead(i)
            if np.linalg.norm(tail - m.site_pos[m.site("post").id, :2]) < .12 and self.time - self.happened[i] > 1.5:
                m.tendon_stiffness[0] = 0

    def trouble(self, i, walking):
        """Starts the hidden problem when the robot has walked far enough, and ends it when the robot reacts well."""
        place = self.robots.place[i, :2].copy()
        self.walked[i] += min(np.linalg.norm(place - self.last[i]), .1) * walking
        self.last[i] = place
        if self.problems[i] and self.happened[i] < 0 and self.walked[i] > self.happens[i] and walking:
            self.go_wrong(i)
        self.let_go(i)
        if self.problems[i] == ICE and self.happened[i] >= 0:
            r = self.robots
            self.on_ice[i] += .1 * (np.abs(place - r.models[i].geom_pos[r.ice, :2]).max() < .4)

    def rough_position(self):
        """Where the robot thinks it is: a little wrong all the time, like a real robot that finds itself on a map."""
        noise = self.drift + self.rng.normal(0, 1, (self.n, 3)) * [.005, .005, .01]
        return self.robots.place[:, :2] + noise[:, :2], self.robots.heading + noise[:, 2]

    def think(self):
        """Every mind gets its rough position and what the feeling networks say, and decides."""
        places, ways = self.rough_position()
        for i, mind in enumerate(self.minds):
            if self.over[i]:
                continue
            self.trouble(i, mind.state == "go")
            truth = self.problems[i] if self.system.get("truth") and self.happened[i] >= 0 and self.time > self.happened[i] + .5 else None
            mind.think(self.time, places[i], ways[i], self.robots.up[i], self.robots.place[i, 2], None if self.chances is None else self.chances[i], self.odd[i], truth)
            self.over[i] = mind.state == "done"
        rows = [i for i, m in enumerate(self.minds) if m.forget]
        if self.feeling and rows:
            self.feeling.forget(rows)
        for i in rows:
            self.minds[i].forget = False

    def advance(self, action):
        """The motors get their orders and the world moves on by 0.02 seconds."""
        self.robots.step(action)
        self.memory.add(self.robots.feel())
        self.time += .02
        self.moment += 1

    def step(self):
        """One moment: feel, think, move."""
        if self.feeling:
            self.chances, self.odd = self.feeling.listen(self.memory.seen, np.array([m.order for m in self.minds]), np.array([m.belief for m in self.minds]))
        if self.moment % THINK == 0:
            self.think()
        orders, beliefs = np.array([m.order for m in self.minds]), np.array([m.belief for m in self.minds])
        action = decide(self.walker, self.memory.seen, orders, beliefs)
        down = np.array([m.state == "rise" for m in self.minds])
        if down.any():
            action[down] = REACH * decide(self.riser, self.memory.seen[down], beliefs[down])
        for i in [i for i, m in enumerate(self.minds) if m.state == "shake"]:
            action[i] = shake(self.time, self.minds[i].phases)
        self.advance(action)

    def run(self):
        while self.time < BATTERY and not self.over.all():
            self.step()
        return [self.result(i) for i in range(self.n)]

    def result(self, i):
        m, problem = self.minds[i], self.problems[i] if self.happened[i] >= 0 else 0
        truth, start = side_of(problem), self.happened[i]
        right = [f for f in m.found if problem and f["side"] == truth and f["times"][-1] >= start]
        return {"problem": int(problem), "name": answer_name(problem), "building": int(self.buildings[i].seed), "on ice": round(float(self.on_ice[i]), 1), "side": truth, "home": bool(m.arrived), "target": bool(m.reached),
                "falls": m.falls, "time": m.log[-1][0] if m.arrived else BATTERY, "found": m.found, "right side": bool(right) if problem else not m.found,
                "right name": any(f["answer"] == problem for f in right), "unknown": any(f["side"] == "unknown" for f in m.found),
                "false findings": sum(f["side"] != "unknown" and (f["side"] != truth or f["times"][0] < start) for f in m.found),
                "noticed after": next((t - start for t, s in m.log if problem and t >= start and "wrong" in s), None), "log": m.log}
