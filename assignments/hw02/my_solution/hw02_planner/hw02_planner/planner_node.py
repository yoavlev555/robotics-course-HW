"""ROS 2 node: plans a route on the received map and drives it one waypoint at a time."""
from pathlib import Path as FilePath

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from rclpy.clock import Clock, ClockType
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from hw02_sim.robot_client import RobotClient

from hw02_planner.cspace import build_cspace
from hw02_planner.grid import GridMap
from hw02_planner.planner import plan_route
from hw02_planner.plotting import save_planning_figure

# reliable + transient local: a subscriber that joins late still gets the last message
LATCHED_QOS = QoSProfile(depth=1, history=HistoryPolicy.KEEP_LAST,
                         reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)


def grid_from_msg(msg):
    info = msg.info
    data = np.asarray(msg.data, dtype=np.int8).reshape(info.height, info.width)
    return GridMap(data, info.resolution, (info.origin.position.x, info.origin.position.y))


def cspace_to_msg(cspace, raw_msg, stamp):
    msg = OccupancyGrid()
    msg.header.frame_id = 'map'
    msg.header.stamp = stamp
    # same size, resolution and origin as the received map
    msg.info = raw_msg.info
    msg.data = cspace.data.flatten().tolist()
    return msg


def roadmap_to_markers(roadmap, stamp):
    nodes = Marker()
    nodes.header.frame_id = 'map'
    nodes.header.stamp = stamp
    nodes.ns = 'roadmap_nodes'
    nodes.id = 0
    nodes.type = Marker.POINTS
    nodes.action = Marker.ADD
    nodes.pose.orientation.w = 1.0
    nodes.scale.x = 0.04
    nodes.scale.y = 0.04
    nodes.color.r, nodes.color.g, nodes.color.b, nodes.color.a = 0.1, 0.4, 0.9, 1.0
    nodes.points = [Point(x=float(x), y=float(y), z=0.02) for x, y in roadmap.nodes]

    edges = Marker()
    edges.header = nodes.header
    edges.ns = 'roadmap_edges'
    edges.id = 1
    edges.type = Marker.LINE_LIST
    edges.action = Marker.ADD
    edges.pose.orientation.w = 1.0
    edges.scale.x = 0.005
    edges.color.r, edges.color.g, edges.color.b, edges.color.a = 0.1, 0.4, 0.9, 0.4
    # LINE_LIST draws a segment between every consecutive pair of points
    edges.points = [Point(x=float(x), y=float(y), z=0.01)
                    for i, j in roadmap.edges for x, y in (roadmap.nodes[i], roadmap.nodes[j])]
    return MarkerArray(markers=[nodes, edges])


def route_to_path(route, stamp):
    path = Path()
    path.header.frame_id = 'map'
    path.header.stamp = stamp
    for x, y in route:
        pose = PoseStamped()
        pose.header = path.header
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.orientation.w = 1.0
        path.poses.append(pose)
    return path


class PlannerNode(Node):
    def __init__(self):
        super().__init__(
            'hw02_planner',
            parameter_overrides=[Parameter('use_sim_time', Parameter.Type.BOOL, True)],
        )
        self.seed = self.declare_parameter('seed', 0).value
        self.samples = self.declare_parameter('samples', 1000).value
        self.k = self.declare_parameter('k', 15).value
        self.radius = self.declare_parameter('radius', 1.5).value
        self.max_tries = self.declare_parameter('max_tries', 3).value
        self.figure_path = self.declare_parameter('figure_path', '').value

        self.map_msg = None
        self.start = None
        self.goal = None
        self.planned = False

        self.robot = RobotClient(self)
        self.route = None
        # route[0] is the start, where the robot already stands
        self.next_waypoint = 1
        self.pending = None
        self.execution_timer = None

        self.create_subscription(OccupancyGrid, '/map', self.on_map, LATCHED_QOS)
        self.create_subscription(PoseStamped, '/hw02/start', self.on_start, LATCHED_QOS)
        self.create_subscription(PoseStamped, '/hw02/goal', self.on_goal, LATCHED_QOS)

        self.cspace_pub = self.create_publisher(OccupancyGrid, '/hw02/cspace', LATCHED_QOS)
        self.roadmap_pub = self.create_publisher(MarkerArray, '/hw02/roadmap', LATCHED_QOS)
        self.path_pub = self.create_publisher(Path, '/hw02/planned_path', LATCHED_QOS)
        self.status_pub = self.create_publisher(String, '/hw02/planner_status', LATCHED_QOS)

        self.get_logger().info('waiting for /map, /hw02/start and /hw02/goal')

    # inputs

    def on_map(self, msg):
        self.map_msg = msg
        self.plan_when_ready()

    def on_start(self, msg):
        self.start = (msg.pose.position.x, msg.pose.position.y)
        self.plan_when_ready()

    def on_goal(self, msg):
        self.goal = (msg.pose.position.x, msg.pose.position.y)
        self.plan_when_ready()

    # planning

    def publish_status(self, text):
        self.status_pub.publish(String(data=text))
        self.get_logger().info(f'status: {text}')

    def plan_when_ready(self):
        if self.planned or self.map_msg is None or self.start is None or self.goal is None:
            return
        self.planned = True
        self.publish_status('planning')

        raw = grid_from_msg(self.map_msg)
        cspace = build_cspace(raw)
        stamp = self.get_clock().now().to_msg()
        self.cspace_pub.publish(cspace_to_msg(cspace, self.map_msg, stamp))

        plan = plan_route(cspace, self.start, self.goal, self.seed,
                          self.samples, self.k, self.radius, self.max_tries)
        self.log_plan(plan)

        if plan.roadmap is not None:
            self.roadmap_pub.publish(roadmap_to_markers(plan.roadmap, stamp))
        self.path_pub.publish(route_to_path(plan.route if plan.found else [], stamp))
        if self.figure_path and plan.roadmap is not None:
            FilePath(self.figure_path).parent.mkdir(parents=True, exist_ok=True)
            save_planning_figure(self.figure_path, raw, cspace, plan.roadmap, self.start, self.goal,
                                 route=plan.route, title=f'seed {self.seed}: {plan.message}')
            self.get_logger().info(f'figure saved to {self.figure_path}')

        if not plan.found:
            # never drive a partial route, the robot stays where it is
            self.publish_status('no_path_found')
            return

        self.publish_status('path_found')
        self.route = plan.route
        self.publish_status('executing')
        # polling from a timer keeps the executor spinning while the robot moves
        self.execution_timer = self.create_timer(
            0.1, self.execution_step, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def log_plan(self, plan):
        line = (f'seed={self.seed} samples={self.samples} k={self.k} radius={self.radius} '
                f'max_tries={self.max_tries} | {plan.message} | '
                f'tries={plan.tries} time={plan.planning_time:.2f}s')
        if plan.roadmap is not None:
            line += f' nodes={len(plan.roadmap.nodes)} edges={len(plan.roadmap.edges)}'
        if plan.found:
            line += f' waypoints={len(plan.route)} length={plan.length:.2f}m'
        self.get_logger().info(line)

    # execution

    def execution_step(self):
        if self.pending is None:
            if self.next_waypoint >= len(self.route):
                self.finish('completed')
                return
            if not self.robot.ready():
                return
            x, y = self.route[self.next_waypoint]
            self.get_logger().info(
                f'go_to waypoint {self.next_waypoint}/{len(self.route) - 1}: ({x:.2f}, {y:.2f})')
            self.pending = self.robot.go_to(float(x), float(y))
            return

        if not self.pending.done():
            return
        result = self.pending.result()
        self.pending = None
        if not result.success:
            self.get_logger().error(f'waypoint {self.next_waypoint} failed: {result.message}')
            # stop the whole sequence after any failure
            self.finish('failed')
            return
        self.next_waypoint += 1

    def finish(self, status):
        self.execution_timer.cancel()
        self.publish_status(status)

    def stop_motion(self):
        """Cancel a go_to that is still running."""
        if self.pending is not None and not self.pending.done():
            self.robot.cancel()
            self.publish_status('failed')
            self.get_logger().warn('interrupted, movement cancelled')


def main():
    # handle Ctrl+C ourselves, so ROS is still up when the motion gets cancelled
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = PlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        node.stop_motion()
        # let the cancel request go out before shutting down
        for _ in range(10):
            rclpy.spin_once(node, timeout_sec=0.05)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()