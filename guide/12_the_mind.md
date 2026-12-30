# 12. The mind and the mission (`mission.py`)

## World and Mind are strictly separated
- **`World`** knows the truth: where the robot is, what is broken, when it starts.
- **`Mind`** knows only the map, a rough position and what the feeling networks say.

If the mind could see the truth by accident, all results would be worthless. So there is one single door between them: the function `think(...)`.

## The states
The mind is a **state machine**: it is always in exactly one state, and clear rules move it to another one. It decides 10 times per second.

| State | What it does | Goes to |
|---|---|---|
| `go` | follow the route | `test` on an alarm, `back` when stuck, `done` when home |
| `test` | stop, back up for 2.2 s, then decide | `go` or `free` |
| `free` | pull a caught foot back out | `go` |
| `back` | stuck: it wanted to walk for 5 s or to turn for 8 s and nothing happened. It marks the place on the map, moves 30 cm away and finds another way. If it gets stuck at the same place again, it tries another direction: back, left, right, forward. If it was in rubble, it avoids all rubble from now on | `go`, or `shake` if it can't get out |
| `rise` | fallen, or sitting lower than 13 cm for 2 s: use the get-up network until it stands for 0.6 s | `go`, or `shake` after 6 s |
| `shake` | still down, or its legs hang between blocks: swing all motors for 1 s | `rise` |
| `done` | home: give the report | |

## The alarm
The robot worries when the chance of "nothing is wrong" is below 35%, or when the surprise is above 3. One worried moment is not enough: it must last about half a second. This prevents most false alarms.

## Me, the world, or I don't know (`conclude`)
Add up the percentages of all 28 body answers = **me**. Add up the 6 world answers = **the world**. The larger one wins.
- Is the best single answer below 50% sure? Then it walks on and keeps listening. After the third time it honestly says **"I don't know"** and goes home.
- Is the answer unsure *and* the surprise very high? Then it says "I don't know" immediately. This is meant for problems it has never met.
- Does everything feel normal again? Then it was a false alarm. After every false alarm it waits a little longer before the next one (2 s, 4 s, 8 s, up to 30 s), like a person who has learned that this noise means nothing.

## The right reaction (`react`)
| Answer | Reaction |
|---|---|
| **Me** | write the damage into the belief (the walking and the get-up network can read it), go home, avoid rubble, walk slower |
| **Path blocked** | mark the place on the map, find another way, **go on with the mission**. Every new bump at the same place adds to the price |
| **Foot caught** | pull it back out, mark the place, **go on** |
| **Slippery floor** | go on, slowly, and don't worry about slipping again |
| **I don't know** | go home carefully and say so |

This is why the question "me or the world?" matters: **a problem of the world is no reason to give up the mission, a problem of the body is.** A wrong answer costs something in both directions.

## Three more useful rules
- **Turning tricks.** If a damaged robot tries to turn on the spot for 2.5 seconds without success, it walks a bow forward, then a bow backward, then tries the other way round.
- **Changing its mind.** While walking home it keeps listening. If another damage gets more than 80% for one second, it corrects the diagnosis.
- **Forgetting.** After a problem is solved, the memory of the feeling network goes back to the last moment at which all was well. With an empty memory it raised false alarms, because it had never learned to start listening in the middle of a walk.

## Does it work?
Short answer from the final exam: it gets home in 100% of the missions in normal buildings and in 94% in hard ones, and its report is right in 90% and 86%. The long answer, with all comparisons and all weak points, is chapter 14.
