"""Run the joint and draw what happened.

python run.py --drop           motor off: let the leg fall from 90 degrees
python run.py                  your controller: lift the leg from 0 to 90 degrees
Add --watch to see it live in a 3D window.
"""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from controller import Controller
from joint import MotorOff, simulate


options = argparse.ArgumentParser()
options.add_argument("--drop", action="store_true")
options.add_argument("--watch", action="store_true")
options = options.parse_args()

if options.drop:
    times, angles = simulate(MotorOff(), start_degrees=90, target_degrees=0, watch=options.watch)
else:
    times, angles = simulate(Controller(), start_degrees=0, target_degrees=90, watch=options.watch)

if len(times):
    last = angles[times > times[-1] - 1]
    print(f"highest angle: {angles.max():.0f} degrees")
    print(f"last second:   between {last.min():.0f} and {last.max():.0f} degrees, middle {(last.min() + last.max()) / 2:.0f}")
    plt.figure(figsize=(9, 4.5))
    plt.plot(times, angles, label="leg")
    if not options.drop:
        plt.axhline(90, color="black", linestyle="--", label="target")
    plt.xlabel("time (seconds)")
    plt.ylabel("angle (degrees)")
    plt.legend(loc="lower right")
    plt.grid(alpha=.3)
    plt.tight_layout()
    name = "drop.png" if options.drop else "result.png"
    plt.savefig(Path(__file__).with_name(name), dpi=110)
    print(f"graph saved: {name}")
