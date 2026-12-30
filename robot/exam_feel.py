"""Exam for the sense of "something is wrong", on robots and worlds that no network has seen.

python exam_feel.py            only the known problems (used while building)
python exam_feel.py --final    also the secret problems: a jammed joint and a cable. Run once, at the very end
"""
import argparse
import json
import numpy as np
from brain import HERE, load
from feel import FRAME, Feeling, examples
from mission import STRANGE, SURE, side_of
import simple
from sim import ANSWERS, BLOCKED, BODY, CABLE, CAUGHT, DEAD, ICE, JAMMED, LOST, WEAK, WORLD

GROUPS = {"nothing": [0], "weak motor": range(WEAK, DEAD), "dead motor": range(DEAD, LOST), "lower leg missing": range(LOST, CAUGHT),
          "foot caught": range(CAUGHT, ICE), "slippery floor": [ICE], "path blocked": [BLOCKED]}
SECRET = {"jammed joint (secret)": [JAMMED + m for m in range(12) if m % 3], "cable (secret)": [CABLE]}     # hips and knees
SIDES = ["fine", "me", "world"]


def listen(heard):
    """Plays what the robots felt to the feeling networks. Returns the chances of every answer and the surprise, at every moment."""
    n, steps, _ = heard.shape
    feeling, chances, odd = Feeling(n), [], []
    seen = np.repeat(heard[:, :1, :FRAME], 3, 1)
    for t in range(steps):
        seen = np.concatenate([heard[:, t:t + 1, :FRAME], seen[:, :2]], 1)
        c, o = feeling.listen(seen, heard[:, t, FRAME:FRAME + 3], heard[:, t, FRAME + 3:])
        chances.append(c), odd.append(o)
    return np.stack(chances, 1), np.stack(odd, 1)


def sides(chances):
    return np.stack([chances[..., 0], chances[..., BODY].sum(-1), chances[..., WORLD].sum(-1)], -1)


if __name__ == "__main__":
    options = argparse.ArgumentParser()
    options.add_argument("--final", action="store_true")
    options.add_argument("--each", type=int, default=250)
    options.add_argument("--seed", type=int, default=3000)
    options = options.parse_args()
    groups = {**GROUPS, **(SECRET if options.final else {})}
    kinds = [np.random.default_rng(options.seed).choice(list(v), options.each) for v in groups.values()]
    problem, group = np.concatenate(kinds), np.repeat(np.arange(len(groups)), options.each)
    true_side = np.array([SIDES.index(side_of(p)) for p in problem])
    known = group < len(GROUPS)
    walker, out = load("walk_told"), {}
    rule = simple.learn(walker)
    first, compare = {}, {}
    print("Every robot walks 1.5 s, then something breaks. It walks on for 1.5 s. Then it walks on or backs up, for 2.5 s.\n")
    print(f"{'right answer to: fine, me or the world?':42s}{'fair score':>11s}" + "".join(f"{g[:17]:>19s}" for g in groups))
    for plan in ("walk", "back"):
        queue = iter(problem)
        heard, truth, alive, _ = examples(walker, len(problem), options.seed, pick=lambda rng: next(queue), seconds=5.6, plan=plan)
        chances, odd = listen(heard)
        for name, t in ((("after 1.5 s of walking", 149),) if plan == "walk" else ()) + ((("walked on 2.5 s", 275) if plan == "walk" else ("backed up 2.5 s", 275)),):
            ok = sides(chances[:, t]).argmax(-1) == true_side
            each = np.array([ok[group == g].mean() for g in range(len(groups))])
            fair = np.mean([ok[known & (true_side == s)].mean() for s in range(3)])
            exact = (chances[:, t].argmax(-1) == problem)
            out[name] = dict(fair=float(fair), each=dict(zip(groups, each.tolist())), exact=dict(zip(groups, [float(exact[group == g].mean()) for g in range(len(groups))])),
                             fell=dict(zip(groups, [float(1 - alive[group == g, t].mean()) for g in range(len(groups))])),
                             surprise=dict(zip(groups, [float(np.median(odd[group == g, t])) for g in range(len(groups))])),
                             strange=dict(zip(groups, [float((odd[group == g, t] > STRANGE).mean()) for g in range(len(groups))])),
                             unsure=dict(zip(groups, [float((chances[group == g, t].max(-1) < SURE).mean()) for g in range(len(groups))])))
            print(f"{name:42s}{fair:11.0%}" + "".join(f"{v:19.0%}" for v in each), flush=True)
            first[name] = (chances[:, t], problem)
            guess = simple.chances(rule, heard, t, len(ANSWERS))                    # the simple method, on exactly the same robots
            ok = sides(guess).argmax(-1) == true_side
            each = [float(ok[group == g].mean()) for g in range(len(groups))]
            fair = float(np.mean([ok[known & (true_side == s)].mean() for s in range(3)]))
            exact = guess.argmax(-1) == problem
            compare[name] = dict(fair=fair, each=dict(zip(groups, each)), exact=dict(zip(groups, [float(exact[group == g].mean()) for g in range(len(groups))])))
            print(f"{'   simple method':42s}{fair:11.0%}" + "".join(f"{v:19.0%}" for v in each), flush=True)
    for title, key in (("exact name right (which motor, which leg)", "exact"), ("robots that fell", "fell"), ("median surprise (1 = normal)", "surprise"),
                       (f"surprise above {STRANGE:g}", "strange"), (f"best answer below {SURE:.0%} sure", "unsure")):
        print(f"\n{title}")
        for name, r in [*out.items()] + ([("   simple method, " + n, r) for n, r in compare.items()] if key == "exact" else []):
            print(f"{name:53s}" + "".join(f"{v:19.1f}" if key == "surprise" else f"{v:19.0%}" for v in r[key].values()))
    chances = np.concatenate([first[n][0][known] for n in first])
    truth = np.concatenate([first[n][1][known] for n in first])
    sure, right = chances.max(-1), chances.argmax(-1) == truth
    print("\nIs the percentage honest? (known problems)")
    out["simple method"] = compare
    out["honest"] = []
    for low, high in ((0, .3), (.3, .5), (.5, .7), (.7, .85), (.85, .95), (.95, 1.01)):
        rows = (sure >= low) & (sure < high)
        if rows.sum() > 20:
            out["honest"].append((float(sure[rows].mean()), float(right[rows].mean()), int(rows.sum())))
            print(f"  says {sure[rows].mean():4.0%} sure   is right {right[rows].mean():4.0%} of the time   ({rows.sum()} answers)")
    json.dump(out, open(HERE / "results" / f"exam_feel{'_final' if options.final else ''}.json", "w"), indent=1)
