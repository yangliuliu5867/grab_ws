#!/usr/bin/env python3
"""ROS 1 Noetic node: 5D MINCO grasp planner + PositionCommand & actuator publisher."""
import math
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from quadrotor_msgs.msg import PositionCommand
from std_msgs.msg import Bool, Float64MultiArray, Int32, String

from grab_sim2real.actuator_interface import ActuatorConfig
from grab_sim2real.ros_bridge_core import PlannerConfig, PlannerRuntime


def _quat_to_yaw(q) -> float:
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


class GraspPlannerNode:
    def __init__(self):
        rospy.init_node('grasp_planner_node')

        p_cfg = PlannerConfig(
            vehicle_mass_kg=float(rospy.get_param('~vehicle_mass_kg', 1.875)),
            payload_mass_kg=float(rospy.get_param('~payload_mass_kg', 0.30)),
            grasp_speed_m_s=float(rospy.get_param('~grasp_speed_m_s', 0.40)),
            approach_speed_limit_m_s=float(rospy.get_param('~approach_speed_limit_m_s', 1.20)),
            transfer_speed_limit_m_s=float(rospy.get_param('~transfer_speed_limit_m_s', 0.80)),
            lift_through_speed_m_s=float(rospy.get_param('~lift_through_speed_m_s', 0.25)),
            loaded_departure_forward_m=float(rospy.get_param('~loaded_departure_forward_m', 0.35)),
            yaw_rate_limit_rad_s=float(rospy.get_param('~yaw_rate_limit_rad_s', 1.20)),
            table_height_m=float(rospy.get_param('~table_height_m', 0.0)),
            box_half_size_m=tuple(rospy.get_param('~box_half_size_m', [0.04, 0.04, 0.04])),
            grip_friction=float(rospy.get_param('~grip_friction', 1.1)),
            grip_stiffness=float(rospy.get_param('~grip_stiffness', 300.0)),
            preload_force_n=float(rospy.get_param('~preload_force_n', 12.0)),
            flight_radius_m=float(rospy.get_param('~flight_radius_m', 3.5)),
        )
        a_cfg = ActuatorConfig(
            delta_max_m=rospy.get_param('~actuator/delta_max_m', None),
            v_max_m_s=rospy.get_param('~actuator/v_max_m_s', None),
            command_mode=str(rospy.get_param('~actuator/command_mode', 'velocity')),
            preclosure_lead_s=float(rospy.get_param('~actuator/preclosure_lead_s', 0.08)),
            entry_gap_margin_m=float(rospy.get_param('~actuator/entry_gap_margin_m', 0.020)),
            grip_compression_m=float(rospy.get_param('~actuator/grip_compression_m', 0.008)),
        )
        self.runtime = PlannerRuntime(p_cfg, a_cfg)

        self.target_center = np.asarray(rospy.get_param('~target_center_m', [1.5, 0.0, 0.45]), dtype=float)
        self.target_yaw = float(rospy.get_param('~target_yaw_rad', 0.0))
        self.delivery_goal = np.asarray(rospy.get_param('~delivery_goal_m', [2.6, 0.0, 1.0]), dtype=float)
        self.rate_hz = float(rospy.get_param('~publish_rate_hz', 50.0))
        self.frame_id = str(rospy.get_param('~frame_id', 'world'))

        self.pos = None
        self.vel = np.zeros(3, dtype=float)
        self.yaw = 0.0
        self.measured_delta = None
        self.fsm_cmd = 0
        self.mission_start_time = None
        self.trajectory_id = 0

        self.cmd_pub = rospy.Publisher(
            rospy.get_param('~position_command_topic', '/position_command'),
            PositionCommand, queue_size=10,
        )
        self.actuator_pub = rospy.Publisher(
            rospy.get_param('~actuator_command_topic', '/grab_sim2real/actuator_cmd'),
            Float64MultiArray, queue_size=10,
        )
        self.loaded_pub = rospy.Publisher(
            rospy.get_param('~loaded_topic', '/grab_sim2real/loaded'),
            Bool, queue_size=10,
        )
        self.phase_pub = rospy.Publisher('/grab_sim2real/phase', String, queue_size=10)

        rospy.Subscriber(rospy.get_param('~pose_topic', '/mavros/local_position/pose'),
                         PoseStamped, self._pose_cb, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~vel_topic', '/mavros/local_position/velocity_local'),
                         TwistStamped, self._vel_cb, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber('/grab_sim2real/target_pose', PoseStamped, self._target_cb, queue_size=5)
        rospy.Subscriber('/grab_sim2real/trigger', Bool, self._trigger_cb, queue_size=5)
        rospy.Subscriber('/fsm_ctrl/command', Int32, self._fsm_cb, queue_size=10)
        rospy.Subscriber('/grab_sim2real/actuator_state', Float64MultiArray, self._actuator_state_cb, queue_size=10)

        rospy.Timer(rospy.Duration(1.0 / self.rate_hz), self._timer_cb)
        rospy.loginfo('grab_sim2real grasp_planner_node ready (mass=%.3f kg, grasp_speed=%.2f m/s)',
                      p_cfg.vehicle_mass_kg, p_cfg.grasp_speed_m_s)

    def _pose_cb(self, msg: PoseStamped):
        p = msg.pose.position
        self.pos = np.array([p.x, p.y, p.z], dtype=float)
        self.yaw = _quat_to_yaw(msg.pose.orientation)

    def _vel_cb(self, msg: TwistStamped):
        v = msg.twist.linear
        self.vel = np.array([v.x, v.y, v.z], dtype=float)

    def _target_cb(self, msg: PoseStamped):
        p = msg.pose.position
        self.target_center = np.array([p.x, p.y, p.z], dtype=float)
        self.target_yaw = _quat_to_yaw(msg.pose.orientation)
        rospy.loginfo('Updated target pose: pos=%s yaw=%.3f rad', self.target_center.tolist(), self.target_yaw)

    def _fsm_cb(self, msg: Int32):
        self.fsm_cmd = int(msg.data)

    def _actuator_state_cb(self, msg: Float64MultiArray):
        if len(msg.data) >= 1 and math.isfinite(msg.data[0]):
            self.measured_delta = float(msg.data[0])

    def _trigger_cb(self, msg: Bool):
        if not msg.data:
            self.mission_start_time = None
            self.runtime.mission = None
            rospy.loginfo('Grasp mission aborted/reset via trigger')
            return
        if self.pos is None:
            rospy.logwarn('Cannot plan grasp mission: waiting for vehicle pose')
            return
        try:
            mission = self.runtime.plan(
                self.pos, self.vel, self.target_center, self.target_yaw,
                self.delivery_goal, initial_yaw=self.yaw, obstacles=(),
            )
            self.trajectory_id += 1
            self.mission_start_time = rospy.Time.now()
            rospy.loginfo('Planned 5D MINCO grasp mission #%d (solve=%.1f ms, end=%.2f s)',
                          self.trajectory_id, mission.solve_time_ms, mission.end_time)
        except Exception as exc:
            rospy.logerr('5D MINCO planning failed: %s', exc)

    def _timer_cb(self, _event):
        if self.mission_start_time is None or self.runtime.mission is None:
            return
        elapsed = (rospy.Time.now() - self.mission_start_time).to_sec()
        cmd, act = self.runtime.sample_step(elapsed, self.measured_delta)

        msg = PositionCommand()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = self.frame_id
        msg.position.x, msg.position.y, msg.position.z = map(float, cmd['position'])
        msg.velocity.x, msg.velocity.y, msg.velocity.z = map(float, cmd['velocity'])
        msg.acceleration.x, msg.acceleration.y, msg.acceleration.z = map(float, cmd['acceleration'])
        msg.yaw = float(cmd['yaw'])
        msg.yaw_dot = float(cmd['yaw_dot'])
        msg.trajectory_id = self.trajectory_id
        msg.trajectory_flag = PositionCommand.TRAJECTORY_STATUS_READY
        self.cmd_pub.publish(msg)

        act_msg = Float64MultiArray()
        act_msg.data = [
            act.delta_target_m,
            act.delta_dot_m_s,
            act.gap_target_m,
            1.0 if act.clamping else 0.0,
            1.0 if act.loaded else 0.0,
        ]
        self.actuator_pub.publish(act_msg)
        self.loaded_pub.publish(Bool(data=act.loaded))
        self.phase_pub.publish(String(data=cmd['phase']))


if __name__ == '__main__':
    try:
        GraspPlannerNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
