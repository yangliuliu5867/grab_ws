#!/usr/bin/env python3
"""ROS 1 Noetic node: closed-loop 5D MINCO grasp planner + 9-point NMPC horizon publisher."""
from __future__ import annotations

import math
import threading
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import State
from quadrotor_msgs.msg import PositionCommand, PositionCommandArray
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float64MultiArray, Int32, String

from grab_sim2real.actuator_interface import ActuatorConfig
from grab_sim2real.ros_bridge_core import HORIZON_DT, HORIZON_POINTS, PlannerConfig, PlannerRuntime

PHASE_STR_TO_CODE = {
    'STOP': 0.0,
    'OPEN': 1.0,
    'CLOSE': 2.0,
    'HOLD': 3.0,
}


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
            require_grasp_confirmation=bool(rospy.get_param('~require_grasp_confirmation', True)),
            miss_window_timeout_s=float(rospy.get_param('~miss_window_timeout_s', 0.45)),
            closure_timeout_s=float(rospy.get_param('~closure_timeout_s', 0.65)),
        )
        a_cfg = ActuatorConfig(
            calibrated=bool(rospy.get_param('~actuator/calibrated', False)),
            allow_uncalibrated_dry_run=bool(rospy.get_param('~actuator/allow_uncalibrated_dry_run', False)),
            delta_max_m=rospy.get_param('~actuator/delta_max_m', None),
            empty_close_delta_m=rospy.get_param('~actuator/empty_close_delta_m', None),
            v_max_m_s=rospy.get_param('~actuator/v_max_m_s', None),
            spool_radius_m=rospy.get_param('~actuator/spool_radius_m', None),
            origin_offset_body_m=tuple(rospy.get_param('~actuator/origin_offset_body_m', [0.0, 0.0, 0.0])),
            command_mode=str(rospy.get_param('~actuator/command_mode', 'velocity')),
            preclosure_lead_s=float(rospy.get_param('~actuator/preclosure_lead_s', 0.08)),
            entry_gap_margin_m=float(rospy.get_param('~actuator/entry_gap_margin_m', 0.020)),
            grip_compression_m=float(rospy.get_param('~actuator/grip_compression_m', 0.008)),
        )
        self.runtime = PlannerRuntime(p_cfg, a_cfg)

        self.target_center = np.asarray(rospy.get_param('~target_center_m', [1.5, 0.0, 0.45]), dtype=float)
        self.target_yaw = float(rospy.get_param('~target_yaw_rad', 0.0))
        self.target_vel = np.zeros(3, dtype=float)
        self.delivery_goal = np.asarray(rospy.get_param('~delivery_goal_m', [2.6, 0.0, 1.0]), dtype=float)
        self.rate_hz = float(rospy.get_param('~publish_rate_hz', 50.0))
        self.frame_id = str(rospy.get_param('~frame_id', 'world'))
        self.state_timeout_s = float(rospy.get_param('~state_timeout_s', 0.25))
        self.target_timeout_s = float(rospy.get_param('~target_timeout_s', 0.35))
        self.use_static_target_without_mocap = bool(rospy.get_param('~use_static_target_without_mocap', False))
        self.allow_manual_trigger = bool(rospy.get_param('~allow_manual_trigger', False))

        self._lock = threading.Lock()
        self.pos: np.ndarray | None = None
        self.quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        self.yaw = 0.0
        self.pose_rx_time: rospy.Time | None = None

        self.vel = np.zeros(3, dtype=float)
        self.vel_rx_time: rospy.Time | None = None
        self.gyro = np.zeros(3, dtype=float)
        self.target_rx_time: rospy.Time | None = None

        self.measured_delta: float | None = None
        self.measured_delta_dot: float = 0.0
        self.grasp_confirmed = False
        self.actuator_empty_limit = False
        self.actuator_load_lost = False
        self.actuator_fault = False
        self.actuator_ready = False
        self.actuator_rx_time: rospy.Time | None = None

        self.armed = False
        self.offboard = False
        self.fsm_cmd = 0
        self.mission_start_time: rospy.Time | None = None
        self.trajectory_id = 0
        self._last_logged_phase = ''

        self.cmd_pub = rospy.Publisher(
            rospy.get_param('~position_command_topic', '/position_command'),
            PositionCommand, queue_size=10,
        )
        self.horizon_pub = rospy.Publisher(
            rospy.get_param('~position_horizon_topic', '/position_command_horizon'),
            PositionCommandArray, queue_size=10,
        )
        self.actuator_pub = rospy.Publisher(
            rospy.get_param('~actuator_command_topic', '/grab_sim2real/actuator_cmd'),
            Float64MultiArray, queue_size=10,
        )
        self.loaded_pub = rospy.Publisher(
            rospy.get_param('~loaded_topic', '/grab_sim2real/loaded'),
            Bool, queue_size=10,
        )
        self.phase_pub = rospy.Publisher('/grab_sim2real/phase', String, queue_size=10, latch=True)
        self.phase_pub.publish(String(data='idle'))

        rospy.Subscriber(rospy.get_param('~pose_topic', '/mavros/local_position/pose'),
                         PoseStamped, self._pose_cb, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~vel_topic', '/mavros/local_position/velocity_local'),
                         TwistStamped, self._vel_cb, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~imu_topic', '/mavros/imu/data'),
                         Imu, self._imu_cb, queue_size=20, tcp_nodelay=True)
        rospy.Subscriber('/mavros/state', State, self._mavros_state_cb, queue_size=10)
        rospy.Subscriber('/grab_sim2real/target_pose', PoseStamped, self._target_cb,
                         queue_size=10, tcp_nodelay=True)
        rospy.Subscriber('/grab_sim2real/target_twist', TwistStamped, self._target_twist_cb,
                         queue_size=10, tcp_nodelay=True)
        rospy.Subscriber('/traj_start_trigger', PoseStamped, self._fsm_trigger_cb, queue_size=5)
        rospy.Subscriber('/fsm_ctrl/command', Int32, self._fsm_cb, queue_size=10)
        rospy.Subscriber('/grab_sim2real/trigger', Bool, self._manual_trigger_cb, queue_size=5)
        rospy.Subscriber('/grab_sim2real/actuator_state', Float64MultiArray, self._actuator_state_cb,
                         queue_size=10, tcp_nodelay=True)
        rospy.Subscriber('/grab_sim2real/grasp_detected', Bool, self._grasp_detected_cb,
                         queue_size=10, tcp_nodelay=True)

        rospy.Timer(rospy.Duration(1.0 / self.rate_hz), self._timer_cb)
        rospy.loginfo(
            'grab_sim2real grasp_planner_node ready (mass=%.3f kg, grasp_speed=%.2f m/s, calibrated=%s)',
            p_cfg.vehicle_mass_kg, p_cfg.grasp_speed_m_s, a_cfg.is_flight_calibrated(),
        )

    def _pose_cb(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        if not all(map(math.isfinite, (p.x, p.y, p.z, q.x, q.y, q.z, q.w))):
            return
        with self._lock:
            self.pos = np.array([p.x, p.y, p.z], dtype=float)
            self.quat_xyzw = np.array([q.x, q.y, q.z, q.w], dtype=float)
            self.yaw = _quat_to_yaw(q)
            self.pose_rx_time = rospy.Time.now()

    def _vel_cb(self, msg: TwistStamped):
        v = msg.twist.linear
        if not all(map(math.isfinite, (v.x, v.y, v.z))):
            return
        with self._lock:
            self.vel = np.array([v.x, v.y, v.z], dtype=float)
            self.vel_rx_time = rospy.Time.now()

    def _imu_cb(self, msg: Imu):
        w = msg.angular_velocity
        if all(map(math.isfinite, (w.x, w.y, w.z))):
            with self._lock:
                self.gyro = np.array([w.x, w.y, w.z], dtype=float)

    def _mavros_state_cb(self, msg: State):
        with self._lock:
            self.armed = bool(msg.armed)
            self.offboard = (msg.mode == 'OFFBOARD')

    def _target_cb(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        if not all(map(math.isfinite, (p.x, p.y, p.z, q.x, q.y, q.z, q.w))):
            return
        with self._lock:
            self.target_center = np.array([p.x, p.y, p.z], dtype=float)
            self.target_yaw = _quat_to_yaw(q)
            self.target_rx_time = rospy.Time.now()
        rospy.loginfo_throttle(2.0, 'Mocap target pose: pos=%s yaw=%.3f rad',
                               np.round(self.target_center, 3).tolist(), self.target_yaw)

    def _target_twist_cb(self, msg: TwistStamped):
        v = msg.twist.linear
        if all(map(math.isfinite, (v.x, v.y, v.z))):
            with self._lock:
                self.target_vel = np.array([v.x, v.y, v.z], dtype=float)

    def _actuator_state_cb(self, msg: Float64MultiArray):
        d = msg.data
        with self._lock:
            if len(d) >= 1 and math.isfinite(d[0]):
                self.measured_delta = float(d[0])
            if len(d) >= 2 and math.isfinite(d[1]):
                self.measured_delta_dot = float(d[1])
            if len(d) >= 4:
                self.grasp_confirmed = bool(d[3] > 0.5)
            if len(d) >= 5:
                self.actuator_empty_limit = bool(d[4] > 0.5)
            if len(d) >= 6:
                self.actuator_load_lost = bool(d[5] > 0.5)
            if len(d) >= 7:
                self.actuator_fault = bool(d[6] > 0.5)
            if len(d) >= 9:
                self.actuator_ready = bool(d[8] > 0.5)
            self.actuator_rx_time = rospy.Time.now()

    def _grasp_detected_cb(self, msg: Bool):
        with self._lock:
            self.grasp_confirmed = bool(msg.data)

    def _stop_and_reset_mission(self, reason: str):
        with self._lock:
            was_active = self.mission_start_time is not None
            hold_load = self.runtime.confirmed_latch
            measured_delta = self.measured_delta
            self.mission_start_time = None
            self.runtime.abort_mission()
        act_stop = self.runtime.actuator.stop_command(measured_delta, hold_load=hold_load)
        self._publish_actuator(act_stop)
        self.loaded_pub.publish(Bool(data=hold_load))
        self.phase_pub.publish(String(data='idle'))
        if was_active:
            rospy.logwarn('Grasp mission stopped (%s); hold_load=%s', reason, hold_load)

    def _start_mission(self, source: str):
        now = rospy.Time.now()
        with self._lock:
            pos = None if self.pos is None else self.pos.copy()
            vel = self.vel.copy()
            yaw = float(self.yaw)
            pose_ok = self.pose_rx_time is not None and (now - self.pose_rx_time).to_sec() <= self.state_timeout_s
            vel_ok = self.vel_rx_time is not None and (now - self.vel_rx_time).to_sec() <= self.state_timeout_s
            target_ok = self.use_static_target_without_mocap or (
                self.target_rx_time is not None and (now - self.target_rx_time).to_sec() <= self.target_timeout_s
            )
            t_center = self.target_center.copy()
            t_yaw = float(self.target_yaw)
            goal = self.delivery_goal.copy()
            d0 = 0.0 if self.measured_delta is None else float(self.measured_delta)
            dd0 = float(self.measured_delta_dot)
            act_ok = (
                bool(self.runtime.actuator.config.allow_uncalibrated_dry_run)
                or (
                    self.actuator_ready
                    and self.actuator_rx_time is not None
                    and (now - self.actuator_rx_time).to_sec() <= self.state_timeout_s
                )
            )

        if pos is None or not pose_ok or not vel_ok:
            rospy.logerr('Refusing grasp mission (%s): vehicle pose/velocity missing or stale', source)
            return
        if not target_ok:
            rospy.logerr('Refusing grasp mission (%s): mocap /grab_sim2real/target_pose missing or stale', source)
            return
        if not act_ok:
            rospy.logerr('Refusing grasp mission (%s): M2006 actuator not calibrated/homed/ready', source)
            return

        try:
            mission = self.runtime.plan(
                pos, vel, t_center, t_yaw, goal,
                initial_yaw=yaw, delta0=d0, delta_dot0=dd0,
                obstacles=(), enforce_calibration=True,
            )
        except Exception as exc:
            rospy.logerr('5D MINCO planning rejected (%s): %s', source, exc)
            self._stop_and_reset_mission('planning_failed')
            return

        with self._lock:
            self.trajectory_id += 1
            traj_id = self.trajectory_id
            self.mission_start_time = rospy.Time.now()
            self._last_logged_phase = ''
        rospy.loginfo(
            'Started 5D MINCO grasp mission #%d via %s (solve=%.1f ms, grasp=%.2f s, firm=%.2f s, end=%.2f s)',
            traj_id, source, mission.solve_time_ms, mission.grasp_time, mission.firm_time, mission.end_time,
        )

    def _fsm_trigger_cb(self, msg: PoseStamped):
        tag = msg.header.frame_id.strip().lower()
        if tag in ('start', 'segment'):
            self._start_mission(f'traj_start_trigger:{tag}')
        elif tag == 'stop':
            self._stop_and_reset_mission('traj_start_trigger:stop')

    def _fsm_cb(self, msg: Int32):
        new_cmd = int(msg.data)
        with self._lock:
            prev_cmd = self.fsm_cmd
            self.fsm_cmd = new_cmd
            active = self.mission_start_time is not None
        if new_cmd == 5 and prev_cmd != 5 and not active:
            self._start_mission('fsm_cmd_5')
        elif prev_cmd in (5, 6) and new_cmd not in (5, 6) and active:
            self._stop_and_reset_mission(f'fsm_cmd_{prev_cmd}_to_{new_cmd}')

    def _manual_trigger_cb(self, msg: Bool):
        if not msg.data:
            self._stop_and_reset_mission('manual_trigger_false')
            return
        if not self.allow_manual_trigger:
            rospy.logwarn('Ignored /grab_sim2real/trigger (set ~allow_manual_trigger:=true for bench debug)')
            return
        self._start_mission('manual_trigger')

    def _publish_actuator(self, act):
        act_msg = Float64MultiArray()
        act_msg.data = [
            float(act.delta_target_m),
            float(act.delta_dot_m_s),
            float(act.gap_target_m),
            1.0 if act.clamping else 0.0,
            1.0 if act.loaded else 0.0,
            PHASE_STR_TO_CODE.get(act.phase_cmd, 1.0),
        ]
        self.actuator_pub.publish(act_msg)

    def _build_pos_cmd(self, row: np.ndarray, stamp: rospy.Time, traj_id: int) -> PositionCommand:
        msg = PositionCommand()
        msg.header.stamp = stamp
        msg.header.frame_id = self.frame_id
        msg.position.x, msg.position.y, msg.position.z = map(float, row[0:3])
        msg.velocity.x, msg.velocity.y, msg.velocity.z = map(float, row[3:6])
        msg.acceleration.x, msg.acceleration.y, msg.acceleration.z = map(float, row[6:9])
        msg.yaw = float(row[9])
        msg.yaw_dot = float(row[10])
        msg.trajectory_id = traj_id
        msg.trajectory_flag = PositionCommand.TRAJECTORY_STATUS_READY
        return msg

    def _timer_cb(self, _event):
        with self._lock:
            if self.mission_start_time is None or self.pos is None:
                return
            now = rospy.Time.now()
            elapsed = (now - self.mission_start_time).to_sec()
            pos = self.pos.copy()
            vel = self.vel.copy()
            quat = self.quat_xyzw.copy()
            gyro = self.gyro.copy()
            t_vel = self.target_vel.copy()
            m_delta = self.measured_delta
            m_delta_dot = self.measured_delta_dot
            confirmed = self.grasp_confirmed
            empty_lim = self.actuator_empty_limit
            load_lost = self.actuator_load_lost
            act_fault = self.actuator_fault
            traj_id = self.trajectory_id

        cmd, horizon, act = self.runtime.step_closed_loop(
            elapsed_s=elapsed,
            pos_world=pos,
            vel_world=vel,
            quat_xyzw=quat,
            gyro_body=gyro,
            target_vel_world=t_vel,
            measured_delta_m=m_delta,
            measured_delta_dot_m_s=m_delta_dot,
            grasp_confirmed=confirmed,
            actuator_empty_limit=empty_lim,
            actuator_load_lost=load_lost,
            actuator_fault=act_fault,
        )

        # Publish 9-point NMPC reference horizon (dt=0.05 s) + current single-point reference
        horizon_msg = PositionCommandArray()
        horizon_msg.header.stamp = now
        horizon_msg.header.frame_id = self.frame_id
        horizon_msg.dt = HORIZON_DT
        for k in range(HORIZON_POINTS):
            pt_stamp = now + rospy.Duration.from_sec(k * HORIZON_DT)
            horizon_msg.points.append(self._build_pos_cmd(horizon[k], pt_stamp, traj_id))
        self.horizon_pub.publish(horizon_msg)
        self.cmd_pub.publish(self._build_pos_cmd(horizon[0], now, traj_id))

        self._publish_actuator(act)
        self.loaded_pub.publish(Bool(data=cmd['loaded']))

        phase_label = cmd['phase'] if not cmd['fail_reason'] else f"failed:{cmd['fail_reason']}"
        if phase_label != self._last_logged_phase:
            self._last_logged_phase = phase_label
            self.phase_pub.publish(String(data=phase_label))
            if cmd['phase'] == 'failed':
                rospy.logerr('Grasp mission entered FAIL-SAFE HOLD: %s', cmd['fail_reason'])
            else:
                rospy.loginfo('Grasp mission phase -> %s (t=%.2f s, loaded=%s)',
                              phase_label, elapsed, cmd['loaded'])


if __name__ == '__main__':
    try:
        GraspPlannerNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
