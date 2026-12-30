"""Checks for lesson 1. Run it after you change controller.py."""
from controller import KP, Controller
from joint import simulate


def check(name, good, hint):
    print(f"{'ok  ' if good else 'NOT YET'} {name}" + ("" if good else f"\n        hint: {hint}"))
    return good


push = lambda angle, target, speed=0.0: Controller().motor(angle, speed, target, 0.002)
print("Step 1: push towards the target")
results = [
    check("leg below the target: the motor lifts it", push(0.0, 1.0) > 0, "is the error positive when the leg is below the target?"),
    check("leg above the target: the motor lowers it", push(1.5, 1.0) < 0, "the sign of the push must follow the sign of the error"),
    check("leg exactly at the target: no push", abs(push(1.0, 1.0)) < 1e-9, "error 0 must give push 0"),
    check("the push is KP times the error", abs(push(0.0, 0.5) - KP * 0.5) < 0.05, "multiply the error by KP, nothing else"),
    check("the leg really goes up in the simulator", simulate(Controller(), 0, 90, 2)[1].max() > 45, "run run.py and look at the graph"),
]
print("Step 1 is done." if all(results) else "Not finished yet.")

print("\nStep 2: brake")
times, angles = simulate(Controller(), 0, 90, 6)
last = angles[times > 5]
brakes = [
    check("at the target but still moving up: the motor pushes back", push(1.0, 1.0, 3.0) < 0, "use speed to push against the movement"),
    check("at the target but still moving down: the motor pushes up", push(1.0, 1.0, -3.0) > 0, "the brake must work in both directions"),
    check("the leg stands still in the last second", last.max() - last.min() < 1, "try a stronger brake"),
]
print("Step 2 is done." if all(results + brakes) else "Not finished yet.")

print("\nStep 3: remember the error")


def pushes_while_stuck():
    """The leg is held 0.5 below the target for one second. Returns the first and the last push."""
    controller = Controller()
    pushes = [controller.motor(1.0, 0.0, 1.5, 0.002) for _ in range(500)]
    return pushes[0], pushes[-1]


first, final = pushes_while_stuck()
memory = [
    check("the push grows while the leg stays below the target", final > first + 0.1, "is the total kept in self.total, so it is not forgotten between calls?"),
    check("the leg rests within half a degree of 90", abs(last - 90).max() < 0.5, "is the total multiplied by KI and added to the push?"),
]
print("Step 3 is done. That is a full PID controller." if all(results + brakes + memory) else "Not finished yet.")
