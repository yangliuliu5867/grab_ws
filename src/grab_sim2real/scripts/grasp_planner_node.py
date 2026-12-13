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
from grab_sim2real.ros_bridge_core import (
    HORIZON_DT, HORIZON_POINTS, PlannerConfig, PlannerRuntime, target_pose_mismatch,
)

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

        min_clamp = rospy.get_param('~mocap_min_clamp_delta_m', None)
        fast_close = rospy.get_param('~actuator/fast_close_delta_m', None)
        p_cfg = PlannerConfig(
            vehicle_mass_kg=float(rospy.get_param('~vehicle_mass_kg', 1.875)),
            payload_mass_kg=float(rospy.get_param('~payload_mass_kg', 0.30)),
            grasp_speed_m_s=float(rospy.get_param('~grasp_speed_m_s', 0.40)),
            approach_speed_limit_m_s=float(rospy.get_param('~approach_speed_limit_m_s', 1.20)),
            transfer_speed_limit_m_s=float(rospy.get_param('~transfer_speed_limit_m_s', 0.80)),
            transfer_acceleration_limit_m_s2=float(rospy.get_param('~transfer_acceleration_limit_m_s2', 1.20)),
            lift_through_speed_m_s=float(rospy.get_param('~lift_through_speed_m_s', 0.25)),
            loaded_departure_forward_m=float(rospy.get_param('~loaded_departure_forward_m', 0.35)),
            yaw_rate_limit_rad_s=float(rospy.get_param('~yaw_rate_limit_rad_s', 1.20)),
            table_height_m=float(rospy.get_param('~table_height_m', 0.0)),
            box_half_size_m=tuple(rospy.get_param('~box_half_size_m', [0.04, 0.04, 0.04])),
            tip_depth_m=float(rospy.get_param('~tip_depth_m', 0.0)),
            grip_friction=float(rospy.get_param('~grip_friction', 1.1)),
            grip_stiffness=float(rospy.get_param('~grip_stiffness', 300.0)),
            preload_force_n=float(rospy.get_param('~preload_force_n', 12.0)),
            flight_radius_m=float(rospy.get_param('~flight_radius_m', 3.5)),
            require_grasp_confirmation=bool(rospy.get_param('~require_grasp_confirmation', True)),
            grasp_confirm_mode=str(rospy.get_param('~grasp_confirm_mode', 'current')),
            mocap_close_hold_s=float(rospy.get_param('~mocap_close_hold_s', 0.15)),
            mocap_min_clamp_delta_m=None if min_clamp is None else float(min_clamp),
            mocap_firm_delta_tolerance_m=float(rospy.get_param('~mocap_firm_delta_tolerance_m', 0.008)),
            mocap_lift_grace_s=float(rospy.get_param('~mocap_lift_grace_s', 0.55)),
            mocap_min_rise_m=float(rospy.get_param('~mocap_min_rise_m', 0.04)),
            mocap_max_horizontal_distance_m=float(rospy.get_param('~mocap_max_horizontal_distance_m', 0.18)),
            mocap_carry_vertical_m=float(rospy.get_param('~mocap_carry_vertical_m', 0.38)),
            mocap_loss_vertical_m=float(rospy.get_param('~mocap_loss_vertical_m', 0.40)),
            mocap_loss_debounce_s=float(rospy.get_param('~mocap_loss_debounce_s', 0.12)),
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
            fast_close_delta_m=None if fast_close is None else float(fast_close),
        )
        self.runtime = PlannerRuntime(p_cfg, a_cfg)

        self.target_center = np.asarray(rospy.get_param('~target_center_m', [1.5, 0.0, 0.45]), dtype=float)
        self.target_yaw = float(rospy.get_param('~target_yaw_rad', 0.0))
        self.symmetric_target_yaw = bool(rospy.get_param('~symmetric_target_yaw', False))
        self.target_vel = np.zeros(3, dtype=float)
        self.delivery_goal = np.asarray(rospy.get_param('~delivery_goal_m', [2.6, 0.0, 1.0]), dtype=float)
        self.delivery_goal_relative_to_target = bool(rospy.get_param('~delivery_goal_relative_to_target', False))
        self.delivery_goal_use_world_z = bool(rospy.get_param('~delivery_goal_use_world_z', False))
        self.rate_hz = float(rospy.get_param('~publish_rate_hz', 50.0))
        self.frame_id = str(rospy.get_param('~frame_id', 'world'))
        self.state_timeout_s = float(rospy.get_param('~state_timeout_s', 0.25))
        self.target_timeout_s = float(rospy.get_param('~target_timeout_s', 0.35))
        self.mocap_timeout_s = float(rospy.get_param('~mocap/timeout_s', 0.25))
        self.use_static_target_without_mocap = bool(rospy.get_param('~use_static_target_without_mocap', False))
        if self.use_static_target_without_mocap and p_cfg.grasp_confirm_mode == 'mocap_carry':
            raise ValueError('mocap_carry requires a live mocap target')
        self.prepare_in_hover = bool(rospy.get_param('~prepare_in_hover', True))
        self.static_target_xy_from_takeoff = self.use_static_target_without_mocap and bool(
            rospy.get_param('~static_target_xy_from_takeoff', False))
        self.takeoff_xy = None
        self.allow_manual_trigger = bool(rospy.get_param('~allow_manual_trigger', False))
        self.hover_altitude = float(rospy.get_param('~hover_altitude', 1.20))
        self.multi_segment = rospy.get_param('/Mission/mode', 'single') == 'multi'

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
        self._planning = False
        self._planning_generation = 0
        self._deferred_fsm_cmd_5 = False
        self._prepared_plan = None
        self._hover_seed = None
        self._hover_since = None
        self._retry_after = rospy.Time(0)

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
        rospy.Subscriber('/fsm_ctrl/command', Int32, self._fsm_cb, queue_size=10)
        if self.static_target_xy_from_takeoff:
            rospy.Subscriber('/single_offboard_fsm/takeoff_origin', PoseStamped,
                             self._takeoff_origin_cb, queue_size=1)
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
            was_flying = self.armed and self.offboard
            self.armed = bool(msg.armed)
            self.offboard = (msg.mode == 'OFFBOARD')
            if was_flying and not (self.armed and self.offboard):
                self._stop_mission_locked('left_armed_offboard')

    def _target_cb(self, msg: PoseStamped):
        if self.use_static_target_without_mocap:
            return
        p = msg.pose.position
        q = msg.pose.orientation
        if not all(map(math.isfinite, (p.x, p.y, p.z, q.x, q.y, q.z, q.w))):
            return
        stamp = msg.header.stamp
        if stamp.is_zero() or abs((rospy.Time.now() - stamp).to_sec()) > self.target_timeout_s:
            return
        with self._lock:
            if self.target_rx_time is not None and stamp <= self.target_rx_time:
                return
            self.target_center = np.array([p.x, p.y, p.z], dtype=float)
            self.target_yaw = _quat_to_yaw(q)
            self.target_rx_time = stamp
        rospy.loginfo_throttle(2.0, 'Mocap target pose: pos=%s yaw=%.3f rad',
                               np.round(self.target_center, 3).tolist(), self.target_yaw)

    def _takeoff_origin_cb(self, msg: PoseStamped):
        p = msg.pose.position
        if math.isfinite(p.x) and math.isfinite(p.y):
            with self._lock:
                self.takeoff_xy = np.array([p.x, p.y], dtype=float)

    def _target_twist_cb(self, msg: TwistStamped):
        if self.use_static_target_without_mocap:
            return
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

    def _stop_mission_locked(self, reason: str):
        self._planning_generation += 1
        self._deferred_fsm_cmd_5 = False
        self._prepared_plan = None
        self._hover_seed = None
        self._hover_since = None
        was_active = self.mission_start_time is not None
        reset_gripper = self.fsm_cmd == 4
        hold_load = self.runtime.hold_load and not reset_gripper
        self.mission_start_time = None
        self.runtime.abort_mission()
        stop_delta = 0.0 if reset_gripper else self.measured_delta
        self._publish_actuator(self.runtime.actuator.stop_command(stop_delta, hold_load=hold_load))
        self.loaded_pub.publish(Bool(data=hold_load))
        self.phase_pub.publish(String(data='idle'))
        if was_active:
            rospy.logwarn('Grasp mission stopped (%s); hold_load=%s', reason, hold_load)

    def _readiness_error(self, now):
        if self.pos is None or any(
            stamp is None or (now - stamp).to_sec() > self.state_timeout_s
            for stamp in (self.pose_rx_time, self.vel_rx_time)
        ):
            return 'vehicle pose/velocity missing or stale'
        if not self.use_static_target_without_mocap and not self._target_pose_fresh(now):
            return 'target pose missing or stale'
        if self.static_target_xy_from_takeoff and self.takeoff_xy is None:
            return 'takeoff origin missing'
        if not self.runtime.actuator.config.allow_uncalibrated_dry_run and (
            not self.actuator_ready or self.actuator_rx_time is None
            or (now - self.actuator_rx_time).to_sec() > self.state_timeout_s
        ):
            return 'M2006 actuator not calibrated/homed/ready'
        return None

    def _target_pose_fresh(self, now, timeout_s=None):
        timeout_s = self.target_timeout_s if timeout_s is None else timeout_s
        return (self.target_rx_time is not None
                and abs((now - self.target_rx_time).to_sec()) <= timeout_s)

    def _start_state(self):
        return (self.pos.copy(), self.vel.copy(), self.yaw,
                self.measured_delta if self.measured_delta is not None else 0.0,
                self.measured_delta_dot)

    def _start_mismatch(self, start, target_pose=None, *, limit_fraction=1.0):
        pos, vel, yaw, delta, delta_dot = self._start_state()
        yaw_error = math.atan2(math.sin(yaw - start[2]), math.cos(yaw - start[2]))
        for name, error, limit, unit in (
            ('position', np.linalg.norm(pos - start[0]), 0.06, 'm'),
            ('velocity', np.linalg.norm(vel - start[1]), 0.10, 'm/s'),
            ('yaw', abs(math.degrees(yaw_error)), 8.0, 'deg'),
            ('winch position', abs(delta - start[3]), 0.005, 'm'),
            ('winch velocity', abs(delta_dot - start[4]), 0.025, 'm/s'),
        ):
            threshold = limit * limit_fraction
            if not error <= threshold:
                return f'{name} drift {error:.4g} {unit} exceeds {threshold:.4g} {unit}'
        if target_pose is not None and not self.use_static_target_without_mocap:
            return target_pose_mismatch(self.target_center, self.target_yaw, *target_pose,
                                        limit_fraction=limit_fraction)
        return None

    def _target_is_moving(self):
        return not self.use_static_target_without_mocap and np.linalg.norm(self.target_vel) > 0.08

    def _hover_plan_mismatch(self, start, target_pose):
        if self._target_is_moving():
            return 'mocap target is moving faster than 0.08 m/s'
        return self._start_mismatch(start, target_pose)

    def _prepared_plan_error(self, now):
        if not (self.armed and self.offboard):
            return 'vehicle not armed in OFFBOARD'
        error = self._readiness_error(now)
        if error:
            return error
        if self._prepared_plan is None:
            return 'pre-solve in progress' if self._planning else 'no prepared trajectory'
        return self._hover_plan_mismatch(*self._prepared_plan[1:])

    def _queue_plan_locked(self, source, *, prepare=False, manual=False):
        if self._planning or self.mission_start_time is not None:
            return
        error = self._readiness_error(rospy.Time.now())
        if error:
            rospy.logwarn('Refusing grasp mission (%s): %s', source, error)
            return
        start = self._start_state()
        target_center = self.target_center.copy()
        target_pose = target_center, self.target_yaw
        delivery_goal = self.delivery_goal.copy()
        if self.static_target_xy_from_takeoff:
            target_center = target_center + np.r_[self.takeoff_xy, 0.0]
            if not self.delivery_goal_relative_to_target:
                delivery_goal[:2] += self.takeoff_xy
        if self.delivery_goal_relative_to_target:
            delivery_goal[:2] += target_center[:2]
            if not self.delivery_goal_use_world_z:
                delivery_goal[2] += target_center[2]
        target_yaw = target_pose[1]
        if self.symmetric_target_yaw:
            start_pos, _, start_yaw, _, _ = start
            dx, dy = target_center[:2] - start_pos[:2]
            ref_yaw = math.atan2(dy, dx) if math.hypot(dx, dy) > 0.20 else start_yaw
            candidates = (math.remainder(target_yaw, math.tau),
                          math.remainder(target_yaw + math.pi, math.tau))
            target_yaw = min(candidates, key=lambda yaw: abs(math.remainder(yaw - ref_yaw, math.tau)))
        target = target_center, target_yaw, delivery_goal
        self._planning = True
        if self._prepared_plan is None:
            self.phase_pub.publish(String(data='planning'))
        rospy.loginfo('Solving 5D MINCO grasp mission (%s)', source)
        threading.Thread(
            target=self._solve_plan,
            args=(self._planning_generation, source, start, target, prepare, manual,
                  self._hover_seed if prepare else None, target_pose),
            daemon=True,
        ).start()

    def _solve_plan(self, generation, source, start, target, prepare, manual, hover_seed, target_pose):
        # Keep a solve in its own runtime until the flight state accepts it.
        solve_error = None
        try:
            candidate = PlannerRuntime(self.runtime.cfg, self.runtime.actuator.config)
            pos, vel, yaw, delta, delta_dot = start
            if hover_seed is not None and target_pose_mismatch(
                target[0], target[1], hover_seed.grasp_center, hover_seed.yaw
            ):
                hover_seed = None
            mission = candidate.plan(
                pos, vel, *target, initial_yaw=yaw, delta0=delta, delta_dot0=delta_dot,
                obstacles=(), enforce_calibration=True, previous_hover=hover_seed,
            )
        except Exception as exc:
            solve_error = exc

        with self._lock:
            self._planning = False
            if generation != self._planning_generation:
                if self._deferred_fsm_cmd_5:
                    self._deferred_fsm_cmd_5 = False
                    self._queue_plan_locked('fsm_cmd_5')
                return
            now = rospy.Time.now()
            if solve_error is not None:
                self._retry_after = now + rospy.Duration(3.0)
                if self._prepared_plan is None:
                    self.phase_pub.publish(String(data='idle'))
                rospy.logerr('5D MINCO planning rejected (%s): %s', source, solve_error)
                return
            valid_command = manual or (
                self.armed and self.offboard and (
                    self.fsm_cmd == 3 if prepare else self.fsm_cmd in (5, 6)
                )
            )
            error = ('flight command changed' if not valid_command else
                     self._readiness_error(now) or (
                         self._hover_plan_mismatch(start, target_pose) if prepare else self._start_mismatch(start)
                     ))
            if error:
                self._retry_after = now + rospy.Duration(1.0)
                if self._prepared_plan is None:
                    self.phase_pub.publish(String(data='idle'))
                rospy.logwarn('Discarded grasp plan (%s): %s', source, error)
                return
            if prepare:
                self._prepared_plan = (candidate, start, target_pose)
                self._hover_seed = candidate.hover_seed
                self.phase_pub.publish(String(data='plan_ready'))
                rospy.loginfo('5D MINCO grasp plan ready (solve=%.1f ms); press 5 to execute', mission.solve_time_ms)
            else:
                self._activate_plan_locked(candidate, source, now)

    def _activate_plan_locked(self, candidate, source, now):
        self._prepared_plan = None
        self._hover_seed = None
        self.runtime = candidate
        self.trajectory_id += 1
        self.mission_start_time = now
        self._last_logged_phase = ''
        mission = candidate.mission
        rospy.loginfo(
            'Started 5D MINCO grasp mission #%d via %s (solve=%.1f ms, grasp=%.2f s, firm=%.2f s, end=%.2f s)',
            self.trajectory_id, source, mission.solve_time_ms, mission.grasp_time, mission.firm_time, mission.end_time,
        )

    def _prepare_in_hover_locked(self, now):
        if not self.prepare_in_hover or self.fsm_cmd != 3:
            return
        ready = self.armed and self.offboard and not self._readiness_error(now)
        refresh_needed = True
        if self._prepared_plan is not None:
            error = self._prepared_plan_error(now)
            if error:
                rospy.logwarn('Prepared grasp plan expired: %s', error)
                self._prepared_plan = None
                self.phase_pub.publish(String(data='planning' if self._planning else 'idle'))
            else:
                # Start replacing the plan before drift reaches the execution limit.
                refresh_needed = bool(self._start_mismatch(*self._prepared_plan[1:], limit_fraction=0.6))
        hover_speed_ok = np.linalg.norm(self.vel) <= 0.05
        if (not ready or abs(self.pos[2] - self.hover_altitude) > 0.12
                or abs(self.measured_delta_dot) > 0.015 or self._target_is_moving()
                or (self.use_static_target_without_mocap and not hover_speed_ok)):
            self._hover_since = None
            return
        if self._hover_since is None:
            self._hover_since = now
        elif (refresh_needed and hover_speed_ok and (now - self._hover_since).to_sec() >= 0.8
              and now >= self._retry_after):
            # Live hover can outlast brief velocity jitter. Take the solve snapshot at low speed.
            self._queue_plan_locked('fixed_target_hover' if self.use_static_target_without_mocap
                                    else 'mocap_target_hover', prepare=True)

    def _fsm_cb(self, msg: Int32):
        new_cmd = int(msg.data)
        with self._lock:
            prev_cmd = self.fsm_cmd
            if new_cmd == prev_cmd:
                return
            self.fsm_cmd = new_cmd
            moving_target_fallback = False
            if new_cmd == 5 and self.prepare_in_hover:
                now = rospy.Time.now()
                error = self._prepared_plan_error(now)
                if not error:
                    self._planning_generation += 1
                    self._activate_plan_locked(self._prepared_plan[0], 'prepared_fsm_cmd_5', now)
                    return
                if not self._target_is_moving():
                    self._stop_mission_locked('prepared_plan_unavailable')
                    rospy.logwarn('No valid prepared grasp plan (%s). Return to cmd 3 and wait for plan_ready.', error)
                    return
                moving_target_fallback = True
            if new_cmd == 4 or prev_cmd in (3, 5, 6):
                self._stop_mission_locked(f'fsm_cmd_{prev_cmd}_to_{new_cmd}')
            if not (self.armed and self.offboard):
                return
            if new_cmd == 5 or (new_cmd == 6 and self.multi_segment):
                # An invalidated hover solve may still hold the single solver slot.
                if moving_target_fallback and self._planning:
                    self._deferred_fsm_cmd_5 = True
                self._queue_plan_locked(f'fsm_cmd_{new_cmd}')

    def _manual_trigger_cb(self, msg: Bool):
        with self._lock:
            if not msg.data:
                self._stop_mission_locked('manual_trigger_false')
            elif self.allow_manual_trigger:
                self._queue_plan_locked('manual_trigger', manual=True)
            else:
                rospy.logwarn('Ignored /grab_sim2real/trigger (set ~allow_manual_trigger:=true for bench debug)')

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
            now = rospy.Time.now()
            if self.mission_start_time is None:
                self._prepare_in_hover_locked(now)
                return
            elapsed = (now - self.mission_start_time).to_sec()
            pos = self.pos.copy()
            vel = self.vel.copy()
            quat = self.quat_xyzw.copy()
            gyro = self.gyro.copy()
            t_vel = self.target_vel.copy()
            box = self.target_center if self._target_pose_fresh(now, self.mocap_timeout_s) else None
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
                box_pos_world=box,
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
