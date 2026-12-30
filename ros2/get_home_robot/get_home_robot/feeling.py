"""Node 3, the feeling: listens to the body all the time and says how likely every problem is.

publishes   /diagnosis (35 percentages and the surprise)     listens to   /imu  /joint_states  /motor_goals  /cmd_vel  /belief  /forget
"""
import numpy as np
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Empty, Float32MultiArray
from .shared import Senses, run


class FeelingNode(Node):
    def __init__(self):
        super().__init__("feeling")
        from brain import Memory
        from feel import Feeling
        self.feeling, self.senses, self.memory, self.started, self.sent = Feeling(1), Senses(), Memory(1), False, None
        self.order, self.belief = np.zeros((1, 3), np.float32), np.zeros((1, 16), np.float32)
        self.out = self.create_publisher(Float32MultiArray, "diagnosis", 10)
        self.create_subscription(Imu, "imu", lambda m: self.feel(imu=m), 10)
        self.create_subscription(JointState, "joint_states", lambda m: self.feel(joints=m), 10)
        self.create_subscription(JointState, "motor_goals", lambda m: setattr(self.senses, "last", np.array(m.position, np.float32)), 10)
        self.create_subscription(Twist, "cmd_vel", lambda m: self.order.__setitem__(0, (m.linear.x, m.linear.y, m.angular.z)), 10)
        self.create_subscription(Float32MultiArray, "belief", lambda m: self.belief.__setitem__(0, m.data), 10)
        self.create_subscription(Empty, "forget", lambda m: self.feeling.forget([0]), 10)

    def feel(self, imu=None, joints=None):
        self.senses.imu, self.senses.joints = imu or self.senses.imu, joints or self.senses.joints
        now = self.senses.moment()
        if now is None:
            return
        stamp = (self.senses.imu.header.stamp.sec, self.senses.imu.header.stamp.nanosec)
        if stamp == self.sent:
            return
        self.memory.add(now[None], None if self.started else [0])
        self.started, self.sent = True, stamp
        chances, odd = self.feeling.listen(self.memory.seen, self.order, self.belief)
        self.out.publish(Float32MultiArray(data=[*chances[0].astype(float).tolist(), float(odd[0])]))


def main():
    run(FeelingNode)
