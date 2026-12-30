"""The collapsed building: a random maze with loops and rubble, a map of it, and A* to find the way.

The map is a grid of squares of 10 by 10 cm. Every square has a price; A* finds the cheapest way from one square to another.
"""
import heapq
import numpy as np

ROOM, WIDE, HIGH = .8, 8, 6                     # the building has 8 x 6 places of 80 cm
SQUARE = .1                                     # one square of the map
THICK, TALL = .06, .3                           # walls
WALLS, RUBBLE = 50, 130                        # how many wall pieces and loose blocks the simulator has in store
NEVER = np.inf


class Building:
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.seed = seed
        self.walls = {}                         # between two neighbouring places: True = there is a wall
        for x in range(WIDE):
            for y in range(HIGH):
                if x + 1 < WIDE:
                    self.walls[(x, y), (x + 1, y)] = True
                if y + 1 < HIGH:
                    self.walls[(x, y), (x, y + 1)] = True
        # a maze: walk around at random and break a wall whenever the next place is new
        start, seen, trail = (0, int(rng.integers(HIGH))), set(), []
        seen.add(start)
        trail.append(start)
        while trail:
            here = trail[-1]
            new = [p for p in self.around(here) if p not in seen]
            if not new:
                trail.pop()
                continue
            there = new[rng.integers(len(new))]
            self.walls[self.pair(here, there)] = False
            seen.add(there)
            trail.append(there)
        # break more walls, so that there is almost always another way
        for pair in self.walls:
            if self.walls[pair] and rng.random() < .35:
                self.walls[pair] = False
        self.home = start
        steps = self.steps_from(start)
        far = [p for p, d in steps.items() if d >= .75 * max(steps.values())]
        self.target = far[rng.integers(len(far))]
        self.rubble = {p for p in steps if rng.random() < .22 and p not in (self.home, self.target)}
        self.blocks = []                        # x, y, height of the top, angle
        for x, y in sorted(self.rubble):
            for _ in range(8):
                self.blocks.append((*((np.array([x, y]) + rng.uniform(.1, .9, 2)) * ROOM), rng.uniform(.004, .028), rng.uniform(0, np.pi)))
        self.blocks = self.blocks[:RUBBLE]

    def around(self, place):
        x, y = place
        return [(a, b) for a, b in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)) if 0 <= a < WIDE and 0 <= b < HIGH]

    def pair(self, a, b):
        return (a, b) if (a, b) in self.walls else (b, a)

    def steps_from(self, start):
        steps, todo = {start: 0}, [start]
        for here in todo:
            for there in self.around(here):
                if there not in steps and not self.walls[self.pair(here, there)]:
                    steps[there] = steps[here] + 1
                    todo.append(there)
        return steps

    def wall_pieces(self):
        """Every wall as a box: middle x, middle y, half length, half width."""
        pieces = [(WIDE * ROOM / 2, y, WIDE * ROOM / 2 + THICK / 2, THICK / 2) for y in (0, HIGH * ROOM)]
        pieces += [(x, HIGH * ROOM / 2, THICK / 2, HIGH * ROOM / 2 + THICK / 2) for x in (0, WIDE * ROOM)]
        for ((x, y), (x2, y2)), wall in self.walls.items():
            if wall:
                pieces.append(((x + 1) * ROOM, (y + .5) * ROOM, THICK / 2, ROOM / 2 + THICK / 2) if x2 > x
                              else ((x + .5) * ROOM, (y + 1) * ROOM, ROOM / 2 + THICK / 2, THICK / 2))
        return pieces

    def middle(self, place):
        return (np.array(place) + .5) * ROOM


class Map:
    """What the robot knows about the building. It can write new things on it."""

    def __init__(self, building):
        self.shape = round(WIDE * ROOM / SQUARE), round(HIGH * ROOM / SQUARE)
        x, y = np.meshgrid(*((np.arange(n) + .5) * SQUARE for n in self.shape), indexing="ij")
        self.x, self.y = x, y
        distance = np.full(self.shape, 9.0)     # how far is the nearest wall?
        for a, b, half_a, half_b in building.wall_pieces():
            distance = np.minimum(distance, np.hypot(np.maximum(np.abs(x - a) - half_a, 0), np.maximum(np.abs(y - b) - half_b, 0)))
        self.closed = distance < .17            # too close to a wall for the robot
        self.near = np.clip((.36 - distance) / .2, 0, 1)
        self.rough = np.zeros(self.shape)
        for place in building.rubble:
            a, b = (round(v * ROOM / SQUARE) for v in place)
            size = round(ROOM / SQUARE)
            self.rough[a:a + size, b:b + size] = 1
        self.extra = np.zeros(self.shape)       # what the robot found out by itself

    def square(self, point):
        return tuple(int(v) for v in np.clip(np.array(point) / SQUARE, 0, np.array(self.shape) - 1))

    def rubble_near(self, point, radius=.3):
        return bool(self.rough[np.hypot(self.x - point[0], self.y - point[1]) < radius].any())

    def mark(self, point, radius, price):
        """Writes on the map: this area costs more. Every new bump at the same place adds up, so sooner or later another way is cheaper."""
        self.extra[np.hypot(self.x - point[0], self.y - point[1]) < radius] += price

    def put_wall(self, middle, way, half_long, half_thick, room=.2):
        """Closes the squares around a wall that stands across the direction `way`."""
        x, y = self.x - middle[0], self.y - middle[1]
        along, across = np.abs(x * way[1] - y * way[0]), np.abs(x * way[0] + y * way[1])
        self.closed |= np.hypot(np.maximum(along - half_long, 0), np.maximum(across - half_thick, 0)) < room

    def route(self, start, goal, careful=False):
        """A*. careful: a damaged robot avoids rubble even if the way around is much longer. Returns points, or None if there is no way."""
        price = 1 + 3 * self.near + (12 if careful else 1) * self.rough + self.extra
        price[self.closed] = NEVER
        start, goal = self.free(start, price), self.free(goal, price)
        if start is None or goal is None:
            return None
        guess = lambda s: np.hypot(s[0] - goal[0], s[1] - goal[1])          # the straight distance: never more than the real one
        best, before, todo = {start: 0.0}, {}, [(guess(start), start)]
        done = set()
        while todo:
            _, here = heapq.heappop(todo)
            if here == goal:
                break
            if here in done:
                continue
            done.add(here)
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                there = here[0] + dx, here[1] + dy
                if not (0 <= there[0] < self.shape[0] and 0 <= there[1] < self.shape[1]) or price[there] == NEVER:
                    continue
                cost = best[here] + np.hypot(dx, dy) * (price[here] + price[there]) / 2
                if cost < best.get(there, NEVER):
                    best[there], before[there] = cost, here
                    heapq.heappush(todo, (cost + guess(there), there))
        if goal not in best:
            return None
        way = [goal]
        while way[-1] != start:
            way.append(before[way[-1]])
        return (np.array(way[::-1]) + .5) * SQUARE

    def free(self, point, price):
        """The nearest square where the robot fits."""
        a, b = self.square(point)
        if price[a, b] < NEVER:
            return a, b
        gap = np.where(price < NEVER, np.hypot(self.x - point[0], self.y - point[1]), 9)
        a, b = np.unravel_index(gap.argmin(), gap.shape)
        return (int(a), int(b)) if gap[a, b] < .5 else None
