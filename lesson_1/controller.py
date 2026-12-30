"""Your part of lesson 1: decide how hard the motor pushes."""

KP = 5.0        # how strongly the motor reacts to the error
KD = 0.3
KI = 5.0 


class Controller:
    def __init__(self):
        self.total = 0.0

    def motor(self, angle, speed, target, dt):
        error = target - angle
        self.total = self.total + error * dt
        return KP * error - KD * speed + KI * self.total
        
