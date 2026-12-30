"""Node 1, the body: the simulated robot in its building. On a real robot this node would be replaced by the motors and sensors.

publishes   /imu  /joint_states  /pose (rough position)     listens to   /motor_goals  /state
"""
import time
import numpy as np
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import String
from .shared import NAMES, run


class Body(Node):
    def __init__(self):
        super().__init__("body")
        from film_mission import number_of
        from mission import BATTERY, World
        self.battery = BATTERY
        problem = self.declare_parameter("problem", "dead back left knee motor").value
        building = self.declare_parameter("building", 1003).value
        self.speed = self.declare_parameter("speed", 1.0).value                 # 1 = real time, 2 = twice as fast
        self.world = World([number_of(problem)], [building], "simple", seed=self.declare_parameter("seed", 0).value)
        self.state, self.told, self.began = "go", False, time.time()
        self.imu, self.joints = self.create_publisher(Imu, "imu", 10), self.create_publisher(JointState, "joint_states", 10)
        self.pose = self.create_publisher(PoseStamped, "pose", 10)
        self.create_subscription(JointState, "motor_goals", self.move, 10)
        self.create_subscription(String, "state", lambda m: setattr(self, "state", m.data), 10)
        self.create_timer(.5, self.wake)                                        # sends the first moment again until the walker answers
        self.get_logger().info(f"building {building}, hidden problem: {problem}")

    def wake(self):
        if self.world.moment == 0:
            self.send()

    def stamp(self, message):
        message.header.stamp.sec, message.header.stamp.nanosec = divmod(self.world.moment * 20_000_000, 1_000_000_000)
        message.header.frame_id = "map"
        return message

    def send(self):
        felt = self.world.memory.seen[0, 0]
        from body import STAND
        imu, joints = self.stamp(Imu()), self.stamp(JointState())
        a, w = imu.linear_acceleration, imu.angular_velocity
        a.x, a.y, a.z = (float(-9.81 * v) for v in felt[:3])
        w.x, w.y, w.z = (float(4 * v) for v in felt[3:6])
        joints.name, joints.position, joints.velocity = NAMES, (felt[6:18] + STAND).tolist(), (20 * felt[18:30]).tolist()
        self.imu.publish(imu), self.joints.publish(joints)
        if self.world.moment % 5 == 0:
            place, way = self.world.rough_position()
            pose = self.stamp(PoseStamped())
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = float(place[0, 0]), float(place[0, 1]), float(self.world.robots.place[0, 2])
            q = self.world.robots.turn[0].copy()                                # full orientation, so that the mind can see whether it is upright
            turn = way[0] - self.world.robots.heading[0]
            w2, z2 = np.cos(turn / 2), np.sin(turn / 2)
            o = pose.pose.orientation
            o.w, o.x, o.y, o.z = float(w2 * q[0] - z2 * q[3]), float(w2 * q[1] - z2 * q[2]), float(w2 * q[2] + z2 * q[1]), float(w2 * q[3] + z2 * q[0])
            self.pose.publish(pose)

    def move(self, goals):
        if (goals.header.stamp.sec, goals.header.stamp.nanosec) != divmod(self.world.moment * 20_000_000, 1_000_000_000):
            return                                                              # an answer to an older moment
        if self.world.moment % 5 == 0:
            self.world.trouble(0, self.state == "go")
            if self.world.happened[0] >= 0 and not self.told:
                self.told = True
                self.get_logger().info(f"{self.world.time:.1f} s: the hidden problem starts now")
        self.world.advance(np.array([goals.position], np.float32))
        if self.state == "done" or self.world.time > self.battery:
            self.get_logger().info("mission over")
            raise SystemExit
        wait = self.began + self.world.time / self.speed - time.time()
        if wait > 0:
            time.sleep(wait)
        self.send()


def main():
    run(Body)
