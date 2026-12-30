"""Node 4, the mind: plans the route, notices problems, decides "me or the world", goes home and reports.

publishes   /cmd_vel  /belief  /state  /plan  /report  /forget     listens to   /pose  /diagnosis
"""
import numpy as np
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Path
from rclpy.node import Node
from std_msgs.msg import Empty, Float32MultiArray, String
from .shared import run


class MindNode(Node):
    def __init__(self):
        super().__init__("mind")
        from building import Building
        from mission import SYSTEMS, Mind
        building = self.declare_parameter("building", 1003).value
        self.mind, self.heard, self.told = Mind(Building(building), SYSTEMS["full"], np.random.default_rng(0)), None, 0
        self.order, self.belief = self.create_publisher(Twist, "cmd_vel", 10), self.create_publisher(Float32MultiArray, "belief", 10)
        self.state, self.report = self.create_publisher(String, "state", 10), self.create_publisher(String, "report", 10)
        self.plan, self.forget = self.create_publisher(Path, "plan", 10), self.create_publisher(Empty, "forget", 10)
        self.create_subscription(Float32MultiArray, "diagnosis", lambda m: setattr(self, "heard", m.data), 10)
        self.create_subscription(PoseStamped, "pose", self.think, 10)

    def think(self, m):
        p, q = m.pose.position, m.pose.orientation
        time = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        way, up = np.arctan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y ** 2 + q.z ** 2)), 1 - 2 * (q.x ** 2 + q.y ** 2)
        mind, chances, odd = self.mind, None, 1.0
        if self.heard is not None:
            chances, odd = np.array(self.heard[:35]), self.heard[35]
        mind.think(time, np.array([p.x, p.y]), way, up, p.z, chances, odd)
        order = Twist()
        order.linear.x, order.linear.y, order.angular.z = (float(v) for v in mind.order)
        self.order.publish(order)
        self.belief.publish(Float32MultiArray(data=mind.belief.astype(float).tolist()))
        self.state.publish(String(data=mind.state))
        if mind.forget:
            self.forget.publish(Empty())
            mind.forget, self.heard = False, None
        for when, text in mind.log[self.told:]:
            self.get_logger().info(f"{when:.1f} s: {text}")
            self.report.publish(String(data=text))
        if len(mind.log) > self.told or time < 1:
            self.plan.publish(self.path(m.header))
        self.told = len(mind.log)

    def path(self, header):
        path = Path(header=header)
        for x, y in self.mind.route if self.mind.route is not None else []:
            step = PoseStamped(header=header)
            step.pose.position.x, step.pose.position.y = float(x), float(y)
            path.poses.append(step)
        return path


def main():
    run(MindNode)
