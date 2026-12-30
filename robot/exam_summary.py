"""Puts the final exam into one table and shows how much luck is in every number.   python exam_summary.py

The range behind a number (Wilson, 95%): if we repeated the exam many times with new buildings, the true value would nearly always lie in there.
"""
import json
import numpy as np
from brain import HERE

BODY_GROUPS = ("weak motor", "dead motor", "lower leg missing")
WORLD_GROUPS = ("foot caught", "slippery floor", "path blocked")
SECRETS = {"jammed joint (secret)": "me", "cable (secret)": "world"}


def spread(right, n):
    """The Wilson range for "right out of n"."""
    if n == 0:
        return 0.0, 1.0
    p, z = right / n, 1.96
    middle, half = (p + z * z / 2 / n) / (1 + z * z / n), z * np.sqrt(p * (1 - p) / n + z * z / 4 / n / n) / (1 + z * z / n)
    return middle - half, middle + half


def show(rows, key):
    right, n = sum(bool(key(r)) for r in rows), len(rows)
    low, high = spread(right, n)
    return f"{right / n:4.0%} ({low:.0%}-{high:.0%})" if n else "-"


if __name__ == "__main__":
    for title, name in (("NORMAL BUILDING", "exam_mission_final_1"), ("HARD BUILDING", "exam_mission_final_hard_2")):
        path = HERE / "results" / f"{name}.json"
        if not path.exists():
            continue
        print(f"\n{title}\n{'':20s}{'home: all':>18s}{'home: body':>18s}{'home: world':>18s}{'target: nothing':>18s}{'target: world':>18s}{'right: all known':>18s}{'false report':>18s}")
        for system, results in json.load(open(path)).items():
            pick = lambda groups: [r for r in results if r["group"] in groups and (r["group"] == "nothing" or r["problem"])]
            known = pick(("nothing", *BODY_GROUPS, *WORLD_GROUPS))
            print(f"{system:20s}" + "".join(f"{v:>18s}" for v in (
                show(results, lambda r: r["home"]), show(pick(BODY_GROUPS), lambda r: r["home"]), show(pick(WORLD_GROUPS), lambda r: r["home"]),
                show(pick(("nothing",)), lambda r: r["target"]), show(pick(WORLD_GROUPS), lambda r: r["target"]), show(known, lambda r: r["right side"]),
                show(pick(("nothing",)), lambda r: r["found"]))))
        print("\nThe secret problems (our robot)")
        for group, side in SECRETS.items():
            rows = [r for r in json.load(open(path))["full"] if r["group"] == group and r["problem"]]
            other = "world" if side == "me" else "me"
            print(f"{group:26s} right side {show(rows, lambda r: r['right side'])}   I don't know {show(rows, lambda r: r['unknown'])}   "
                  f"wrong side only {show(rows, lambda r: not r['right side'] and any(f['side'] == other for f in r['found']))}   nothing noticed {show(rows, lambda r: not r['found'])}")
