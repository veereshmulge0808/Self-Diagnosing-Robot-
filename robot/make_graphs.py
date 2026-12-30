"""Draws the graphs for the guide from the saved results.   python make_graphs.py"""
import json
import re
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from brain import HERE

OUT, RESULTS = HERE.parent / "guide", HERE / "results"
BLUE, ORANGE, AQUA, YELLOW, PINK = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, GREY = "#191919", "#666666"
plt.rcParams.update({"font.size": 12, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY, "axes.edgecolor": "#cccccc",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#ebebeb", "grid.linewidth": 1, "axes.axisbelow": True,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": INK})


def read(name):
    path = RESULTS / f"{name}.json"
    return json.load(open(path)) if path.exists() else None


def smooth(values, width=15):
    values = np.asarray(values, float)
    padded = np.pad(values, (width // 2, width - 1 - width // 2), mode="edge")
    return np.convolve(padded, np.ones(width) / width, "valid")


def save(figure, name):
    figure.savefig(OUT / f"{name}.png", dpi=110)
    plt.close(figure)
    print("graph saved:", name)


def bars(axes, names, groups, percent=True, limit=1.0):
    """groups: label -> (values, colour). Thin horizontal bars with the number at the end."""
    thick = min(.8 / len(groups), .3)
    for k, (label, (values, color)) in enumerate(groups.items()):
        y = np.arange(len(names)) + (k - (len(groups) - 1) / 2) * (thick + .03)
        axes.barh(y, values, height=thick, color=color, label=label)
        for a, v in zip(y, values):
            if np.isfinite(v):
                axes.annotate(f"{v:.0%}" if percent else f"{v:.1f}", (v, a), (5, 0), textcoords="offset points", va="center", fontsize=9.5, color=INK)
    axes.set_yticks(np.arange(len(names)), names, color=INK)
    axes.set_ylim(len(names) - .5, -.5)
    axes.set_xlim(0, limit * 1.08)
    axes.grid(axis="y", visible=False)
    if percent:
        axes.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))


# learning to walk: all repeats
kinds = {"told": ("told what is broken", BLUE), "untold": ("never told", ORANGE), "healthy": ("only ever healthy", AQUA)}
figure, (left, right) = plt.subplots(1, 2, figsize=(13, 4.6), layout="constrained")
chosen = read("choose_walker") or {}
for kind, (label, color) in kinds.items():
    best = chosen.get(kind, {}).get("best", f"walk_{kind}_0")
    first = best.replace("_more", "").replace("_start", "")
    for path in sorted(RESULTS.glob(f"walk_{kind}_*.json")):
        h, name = json.load(open(path)), path.stem
        before = 1800 if name.endswith(("_more", "_start")) else 0                      # extra practice goes on where another run ended
        x = [(before + r["round"] + 1) * 1536 * 24 / 1e6 for r in h]
        thick = name in (best, first)
        style = dict(color=color, lw=2.2 if thick else 1, alpha=1 if thick else .5)
        left.plot(x, smooth([r["falls"] for r in h]), label=label if name == first else None, **style)
        right.plot(x, smooth([r["speed_error"] for r in h]) * 100, **style)
left.set(title="Falls per robot per minute", xlabel="decisions tried (millions)", yscale="log")
left.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
right.set(title="Average speed error (cm per second)", xlabel="decisions tried (millions)", ylim=(0, None))
left.legend(frameon=False)
save(figure, "walk_curve")

# learning to get up
h = read("rise_told_0")
if h:
    figure, axes = plt.subplots(figsize=(11, 4.4), layout="constrained")
    axes.plot([r["round"] for r in h], smooth([r.get("stood_up", np.nan) for r in h], 25), color=BLUE, lw=2)
    axes.set(title="Getting up on free floor: share of robots that stand at the end of a try", xlabel="round (one round = 49,152 decisions)", ylim=(0, 1))
    axes.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    save(figure, "rise_curve")

# how weak must a motor be
p = read("placebo")
if p:
    figure, axes = plt.subplots(figsize=(9, 4.4), layout="constrained")
    x, body, motor = np.array(p["weak"]).T
    axes.plot(x, body, color=BLUE, lw=2, marker="o", ms=8, mec="white", mew=2, label="notices that its body has a problem")
    axes.plot(x, motor, color=ORANGE, lw=2, marker="o", ms=8, mec="white", mew=2, label="also names the right one of 12 motors")
    axes.axvspan(.2, .5, color="#f3f3f5", zorder=0)
    axes.text(.35, .04, "seen in practice", ha="center", color=GREY)
    axes.set(title="How weak must a motor be before the robot notices?", xlabel="strength that is left in the motor", ylim=(0, 1.04))
    axes.invert_xaxis()
    axes.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes.legend(frameon=False, loc="upper left")
    save(figure, "weak_motor")

# is the percentage honest
f = read("exam_feel_final") or read("exam_feel")
if f:
    figure, axes = plt.subplots(figsize=(6.4, 5.4), layout="constrained")
    said, right_, count = np.array(f["honest"]).T
    axes.plot([0, 1], [0, 1], color=GREY, lw=1.5, ls=(0, (6, 4)))
    axes.text(.52, .47, "perfectly honest", rotation=42, color=GREY, ha="center", va="top")
    axes.plot(said, right_, color=BLUE, lw=2, marker="o", ms=9, mec="white", mew=2)
    axes.set(title='"85% sure" should be right 85% of the time', xlabel="how sure it says it is", ylabel="how often it is right", xlim=(0, 1.03), ylim=(0, 1.03), aspect="equal")
    for axis in (axes.xaxis, axes.yaxis):
        axis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    save(figure, "honest")

# whole missions: the final exam, or the last practice exam as long as there is no final one
def missions(hard):
    files = sorted(RESULTS.glob(f"exam_mission_final{hard}_[0-9]*.json")) or sorted(RESULTS.glob(f"exam_mission{hard}_[0-9]*.json"))[-1:]
    return json.load(open(files[-1])) if files else None


normal, hard = missions(""), missions("_hard")
if normal and hard:
    from exam_feel import GROUPS, SECRET
    from mission import side_of
    order = [g for g in [*GROUPS, *SECRET] if any(r["group"] == g for r in hard["full"])]
    share = lambda rows, key: float(np.mean([key(r) for r in rows])) if rows else np.nan
    pick = lambda results, system, g: [r for r in results[system] if r["group"] == g and (g == "nothing" or r["problem"])]
    home, right = lambda r: r["home"], lambda r: r["right side"]

    figure, (left, middle) = plt.subplots(1, 2, figsize=(13, 8), layout="constrained", sharey=True)
    shown = {"full": ("our robot", BLUE), "tough, never asks": ("tough walker, never asks what is wrong", ORANGE), "simple": ("healthy walker, never asks", AQUA)}
    for axes, results, title in ((left, normal, "Got home: normal building"), (middle, hard, "Got home: hard building")):
        bars(axes, order, {label: ([share(pick(results, s, g), home) for g in order], color) for s, (label, color) in shown.items()})
        axes.set_title(title)
    figure.legend(*left.get_legend_handles_labels(), loc="outside upper left", ncols=3, frameon=False)
    save(figure, "got_home")

    figure, (left, middle) = plt.subplots(1, 2, figsize=(13, 6.4), layout="constrained", sharey=True)
    for axes, results, title in ((left, normal, "Right report: normal building"), (middle, hard, "Right report: hard building")):
        bars(axes, order, {"with the back-up test": ([share(pick(results, "full", g), right) for g in order], BLUE),
                           "deciding at once": ([share(pick(results, "no back-up test", g), right) for g in order], ORANGE)})
        axes.set_title(title)
    figure.legend(*left.get_legend_handles_labels(), loc="outside upper left", ncols=2, frameon=False)
    save(figure, "report_right")
