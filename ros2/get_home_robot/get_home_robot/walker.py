"""Node 2, the walker: turns "walk forward at 0.4 m/s" into 12 motor goals, 50 times a second. Also gets the robot up after a fall.

publishes   /motor_goals     listens to   /imu  /joint_states  /cmd_vel  /belief  /state
"""
import numpy as np
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Float32MultiArray, String
from .shared import NAMES, Senses, run


class Walker(Node):
    def __init__(self):
        super().__init__("walker")
        from brain import Memory, decide, load
        from mission import shake
        from practice import REACH
        self.shake, self.phases = shake, np.random.default_rng(0).uniform(0, 2 * np.pi, 12)
        self.decide, self.reach, self.walk, self.rise = decide, REACH, load("walk_told"), load("rise_told_0")
        self.senses, self.memory, self.started, self.sent = Senses(), Memory(1), False, None
        self.order, self.belief, self.state = np.zeros((1, 3), np.float32), np.zeros((1, 16), np.float32), "go"
        self.goals = self.create_publisher(JointState, "motor_goals", 10)
        self.create_subscription(Imu, "imu", lambda m: self.feel(imu=m), 10)
        self.create_subscription(JointState, "joint_states", lambda m: self.feel(joints=m), 10)
        self.create_subscription(Twist, "cmd_vel", self.hear_order, 10)
        self.create_subscription(Float32MultiArray, "belief", lambda m: self.belief.__setitem__(0, m.data), 10)
        self.create_subscription(String, "state", lambda m: setattr(self, "state", m.data), 10)

    def hear_order(self, m):
        self.order[0] = m.linear.x, m.linear.y, m.angular.z

    def feel(self, imu=None, joints=None):
        self.senses.imu, self.senses.joints = imu or self.senses.imu, joints or self.senses.joints
        now = self.senses.moment()
        if now is None:
            return
        stamp = (self.senses.imu.header.stamp.sec, self.senses.imu.header.stamp.nanosec)
        if stamp != self.sent:                                                  # a new moment (not the first one sent again)
            self.memory.add(now[None], None if self.started else [0])
            self.started, self.sent = True, stamp
            if self.state == "rise":
                self.senses.last = self.reach * self.decide(self.rise, self.memory.seen, self.belief)[0]
            elif self.state == "shake":                                         # did not get up: shake free, then try again
                self.senses.last = self.shake(stamp[0] + stamp[1] * 1e-9, self.phases).astype(np.float32)
            else:
                self.senses.last = self.decide(self.walk, self.memory.seen, self.order, self.belief)[0]
        goals = JointState(name=NAMES, position=self.senses.last.astype(float).tolist())
        goals.header.stamp = self.senses.imu.header.stamp
        self.goals.publish(goals)


def main():
    run(Walker)
