"""Whole missions in buildings that the robot has never seen: does it get home, and is its report right?

python exam_mission.py [--each 40] [--systems full simple] [--final] [--rubble 2]
--final also uses the secret problems, and buildings that were never used while building the robot. Run once, at the very end.
"""
import argparse
import json
import time
import numpy as np
from brain import HERE
from exam_feel import GROUPS, SECRET
from mission import SYSTEMS, World

options = argparse.ArgumentParser()
options.add_argument("--each", type=int, default=40)
options.add_argument("--systems", nargs="*", default=list(SYSTEMS))
options.add_argument("--final", action="store_true")
options.add_argument("--seed", type=int, default=1)
options.add_argument("--rubble", type=float, default=1, help="how high the loose blocks are: 1 = up to 2.8 cm, as in the practice")
options = options.parse_args()

groups = {**GROUPS, **(SECRET if options.final else {})}
rng = np.random.default_rng(options.seed)
problems = np.concatenate([rng.choice(list(v), options.each) for v in groups.values()])
group = np.repeat(list(groups), options.each)
buildings = (50000 if options.final else 1000) + options.seed * 1000 + np.arange(len(problems))
everything = {}
mean = lambda values: float(np.mean(values)) if len(values) else float("nan")
for system in options.systems:
    began = time.time()
    results = World(problems, buildings, system, seed=options.seed, rubble=options.rubble).run()
    for r, g in zip(results, group):
        r["group"] = str(g)
    everything[system] = results
    print(f"\n=== {system}   ({len(results)} missions, {time.time() - began:.0f} s)")
    print(f"{'problem':24s}{'got home':>10s}{'target':>9s}{'falls':>7s}{'time':>7s}{'noticed':>9s}{'after':>8s}{'right side':>12s}{'right name':>12s}{'false extra':>13s}{'I dont know':>13s}")
    for g in groups:
        rows = [r for r in results if r["group"] == g and (g == "nothing" or r["problem"])]
        delay = [r["noticed after"] for r in rows if r["noticed after"] is not None]
        print(f"{g:24s}{mean([r['home'] for r in rows]):10.0%}{mean([r['target'] for r in rows]):9.0%}{mean([r['falls'] for r in rows]):7.1f}{mean([r['time'] for r in rows if r['home']]):6.0f}s"
              f"{len(delay) / max(len(rows), 1):9.0%}{np.median(delay) if delay else float('nan'):7.1f}s{mean([r['right side'] for r in rows]):12.0%}{mean([r['right name'] for r in rows if r['problem']]):12.0%}"
              f"{mean([r['false findings'] > 0 for r in rows]):13.0%}{mean([r['unknown'] for r in rows]):13.0%}")
    print(f"{'all':24s}{mean([r['home'] for r in results]):10.0%}{mean([r['target'] for r in results]):9.0%}{mean([r['falls'] for r in results]):7.1f}", flush=True)
json.dump(everything, open(HERE / "results" / f"exam_mission{'_final' if options.final else ''}{'_hard' if options.rubble > 1 else ''}_{options.seed}.json", "w"), default=float)
