"""Three legs, one controller: healthy, weak motor, heavier weight. Draws compare.png."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from controller import KI, Controller
from joint import MotorOff, simulate

LEGS = [("healthy", dict(), dict(color="#257de0", lw=6, alpha=.4)),
        ("heavier weight (0.8 kg)", dict(weight=0.8), dict(color="#00b894", lw=2.2)),
        ("weak motor (60%)", dict(strength=0.6), dict(color="#f47230", lw=2.2, ls=(0, (4, 2))))]


class Recorder:
    """Passes everything to your controller and writes down how hard its memory pushes."""

    def __init__(self):
        self.yours, self.memory = Controller(), []

    def motor(self, angle, speed, target, dt):
        push = self.yours.motor(angle, speed, target, dt)
        self.memory.append(KI * self.yours.total)
        return push


plt.rcParams.update({"font.size": 12, "text.color": "#191919", "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
                     "axes.edgecolor": "#cccccc", "axes.spines.top": False, "axes.spines.right": False})
figure, (lift, inside, swing) = plt.subplots(1, 3, figsize=(16, 5.6))
print(f"{'':26s}{'rests at':>10s}{'memory push':>14s}{'motor off: still swings (last second)':>40s}")
for name, leg, style in LEGS:
    recorder = Recorder()
    times, angles = simulate(recorder, 0, 90, **leg)
    lift.plot(times, angles, label=name, **style)
    inside.plot(times, recorder.memory, **style)
    off_times, off_angles = simulate(MotorOff(), 90, 0, **leg)
    swing.plot(off_times, off_angles, **style)
    print(f"{name:26s}{angles[-1]:8.0f}°{recorder.memory[-1]:14.2f}{abs(off_angles[off_times > 5]).max():30.0f}° each way")

lift.axhline(90, color="#666666", lw=1.5, ls=(0, (6, 4)), zorder=0)
lift.text(6, 93, "target 90°", ha="right", color="#666666")
for axes, title, label in ((lift, "1. Lift the leg: all end at 90°", "angle (degrees)"),
                           (inside, "2. Inside: the memory pushes harder", "push from the memory"),
                           (swing, "3. Motor off: only the heavy leg differs", "angle (degrees)")):
    axes.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=12)
    axes.set_xlabel("time (seconds)")
    axes.set_ylabel(label)
    axes.grid(color="#ebebeb", lw=1)
    axes.set_axisbelow(True)
    axes.set_xlim(0, 6.05)
figure.legend(*lift.get_legend_handles_labels(), loc="upper left", ncols=3, frameon=False, fontsize=13, bbox_to_anchor=(.03, 1))
figure.tight_layout(rect=(0, 0, 1, .93))
figure.savefig(Path(__file__).with_name("compare.png"), dpi=100)
print("graph saved: compare.png")
