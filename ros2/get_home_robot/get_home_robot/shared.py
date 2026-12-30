"""What several nodes need: the way to the robot code, and turning ROS messages into the 42 numbers the networks know."""
import os
import sys
import numpy as np

sys.path.insert(0, os.environ.get("ROBOT_CODE", os.path.expanduser("~/robot_project/robot")))

NAMES = [f"{leg}_{joint}" for leg in ("front_left", "front_right", "back_left", "back_right") for joint in ("side", "hip", "knee")]


class Senses:
    """Puts /imu, /joint_states and /motor_goals back together into one moment of feelings (see feel() in sim.py)."""

    def __init__(self):
        from body import STAND
        self.stand, self.imu, self.joints, self.last = STAND, None, None, np.zeros(12, np.float32)

    def moment(self):
        """The 42 numbers, or None while the two messages do not belong to the same moment."""
        if self.imu is None or self.joints is None or self.imu.header.stamp != self.joints.header.stamp:
            return None
        a, w = self.imu.linear_acceleration, self.imu.angular_velocity
        tilt = -np.array([a.x, a.y, a.z]) / 9.81                # a sensor that stands still measures "up"
        return np.concatenate([tilt, .25 * np.array([w.x, w.y, w.z]), np.array(self.joints.position) - self.stand,
                               .05 * np.array(self.joints.velocity), .4 * self.last]).astype(np.float32)


def run(node_class):
    import rclpy
    from rclpy.executors import ExternalShutdownException
    rclpy.init()
    node = node_class()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException, SystemExit):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
