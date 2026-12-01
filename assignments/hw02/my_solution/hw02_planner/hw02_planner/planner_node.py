import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter


class PlannerNode(Node):
    def __init__(self):
        # use_sim_time=True: the node's clock follows /clock from Gazebo, not the wall clock.
        super().__init__(
            'hw02_planner',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )
        use_sim = self.get_parameter('use_sim_time').value
        self.get_logger().info(f'hw02_planner started (use_sim_time={use_sim})')


def main():
    rclpy.init()
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()