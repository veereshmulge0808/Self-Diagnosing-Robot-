# 11. The building, the map and the way (`building.py`)

## The building
Every building is random: 8 × 6 places of 80 cm, so 6.4 × 4.8 m.

1. Start with walls everywhere.
2. Walk around at random and break a wall whenever the next place is new. When stuck, go back. This always gives a maze in which every place can be reached (**depth-first search**).
3. Break 35% of the other walls, so that there are loops. Without loops, one blocked path would lock the robot in.
4. About 22% of the places are full of rubble.
5. Home is on the left side; the target is one of the places that are furthest away.

The same number (`seed`) always gives the same building, so every test can be repeated.

## The map
A grid of 64 × 48 squares of 10 cm. Every square has a price:

| Square | Price |
|---|---|
| Normal | 1 |
| Close to a wall | up to 4 |
| Rubble, healthy robot | +1 |
| Rubble, damaged robot | **+12** |
| Closer than 17 cm to a wall | closed: the robot does not fit |
| What the robot wrote on it by itself | +3 (ice) to +200 (blocked) |

So a healthy robot takes the short way through the rubble and a damaged one walks around it. The same method is used in Nav2, the navigation system of ROS 2, where it is called a **costmap**.

## A*: the cheapest way
A* (say "A star") keeps a list of places it has reached and always continues with the most promising one:

> price so far + straight distance to the goal

The second part is the **heuristic**: a guess that is never higher than the truth. That is why A* finds the cheapest way and still does not waste time searching in the wrong direction. Without the guess it is Dijkstra's algorithm, which searches in all directions.

`heapq` keeps the list sorted. `before` remembers where we came from, so that at the end the way can be read backwards from the goal.

## Following the way (pure pursuit)
Look at a point on the route 30 cm ahead, turn towards it, and walk. If the point is far to the side, first turn, then walk: `speed * cos(off)³` is almost 0 when the direction is wrong. The result is three numbers (forward, sideways, turn), the **order** for the walking network.

## Where am I?
The robot is told its rough position, with an error of about 2 cm and 1°. A real robot would work this out with a laser scanner (SLAM or AMCL). **We did not build that part**; it is one of the honest shortcuts of this project.
