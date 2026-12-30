"""Every kind of walker was trained three times with different random starts. This picks the best run of each kind, with the same rule for all.

The rule: average of how well 17 bodies (healthy and 16 damages) follow 7 orders. The robots here are not the ones of the final exam.
python choose_walker.py  ->  networks/walk_told.pt, walk_untold.pt, walk_healthy.pt
"""
import json
import shutil
import numpy as np
from brain import HERE
from exam_orders import follow
from sim import CAUGHT, DEAD

if __name__ == "__main__":
    answers, results = [0, *range(DEAD, CAUGHT)], {}
    for kind in ("told", "untold", "healthy"):
        runs = {}
        for path in sorted((HERE / "networks").glob(f"walk_{kind}_*.pt")):
            table = follow(path.stem, answers, tell=kind == "told").clip(0, 1)
            runs[path.stem] = dict(healthy=float(table[0].mean()), damaged=float(table[1:].mean()), worst=float(table[1:].mean(1).min()), all=float(table.mean()))
            print(f"{path.stem:18s} healthy {table[0].mean():4.0%}   damaged {table[1:].mean():4.0%}   worst damage {table[1:].mean(1).min():4.0%}   together {table.mean():4.0%}", flush=True)
        best = max(runs, key=lambda k: runs[k]["all"])
        shutil.copy(HERE / "networks" / f"{best}.pt", HERE / "networks" / f"walk_{kind}.pt")
        print(f"   -> {best}\n")
        results[kind] = dict(runs=runs, best=best)
    json.dump(results, open(HERE / "results" / "choose_walker.json", "w"), indent=1)
