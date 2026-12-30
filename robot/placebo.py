"""Placebo test: robots get the label "broken", but nothing real happens to them. An honest network must answer "nothing".

Also: how weak must a motor be before the robot notices?   python placebo.py
"""
import json
import numpy as np
from brain import HERE, load
from exam_feel import GROUPS, listen, sides
from feel import examples
from sim import WEAK, Robots

walker, rng, out = load("walk_told"), np.random.default_rng(0), {}
real = Robots.break_it

problem = np.concatenate([rng.choice(list(v), 60) for v in GROUPS.values()])
queue = iter(problem)
Robots.break_it = lambda self, i, answer: self.answer.__setitem__(i, answer)            # only the label, no damage
chances, _ = listen(examples(walker, len(problem), 4000, pick=lambda r: next(queue), seconds=5.6, plan="walk")[0])
said = chances[:, 275].argmax(-1)
out["placebo says nothing"], out["placebo right by luck"] = float((said == 0).mean()), float((said == problem)[problem > 0].mean())
print(f"placebo: answers 'nothing' in {out['placebo says nothing']:.0%} of cases; names the fake problem in {out['placebo right by luck']:.0%}")

print("\nHow weak must a motor be? (all 12 motors, 4 s after it got weak)\n strength   notices a body problem   names the right motor")
out["weak"] = []
for share in (.9, .8, .7, .6, .5, .4, .3, .2, .1):
    def weaken(self, i, answer):
        shares = self.share[i].copy()
        shares[answer - WEAK] = share
        self.strength(i, shares)
        self.answer[i] = answer
    Robots.break_it = weaken
    problem = np.tile(np.arange(WEAK, WEAK + 12), 25)
    queue = iter(problem)
    chances, _ = listen(examples(walker, len(problem), 4100, pick=lambda r: next(queue), seconds=5.6, plan="walk")[0])
    now = chances[:, 275]
    motor = (now[:, 1:13] + now[:, 13:25]).argmax(-1)
    row = (share, float((sides(now).argmax(-1) == 1).mean()), float(((sides(now).argmax(-1) == 1) & (motor == problem - WEAK)).mean()))
    out["weak"].append(row)
    print(f"{row[0]:8.0%}{row[1]:22.0%}{row[2]:24.0%}", flush=True)
Robots.break_it = real
json.dump(out, open(HERE / "results" / "placebo.json", "w"))
