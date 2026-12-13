#!/usr/bin/env python3
"""ROS 1 Noetic node: DJI M2006 + C610 SocketCAN actuator driver & current-based grasp detector.

Features:
- Non-blocking 100 Hz SocketCAN RX/TX loop (1 Mbps standard CAN frames 0x200 / 0x1FF, feedback 0x200+ID).
- Explicit calibration & homing safety interlocks (never moves an uncalibrated or unhomed winch).
- `/grab_sim2real/zero_actuator` (std_srvs/Trigger) service to zero open-jaw position on the bench
  (strictly rejected while PX4 is armed).
- 4-criterion current-based grasp detection (`M2006GraspDetector`): filtered residual current +
  low-speed stall + valid stroke window (rejecting empty end-stop stall) + confirmation debounce,
  automatic current step-down to `hold_current_raw`, mid-air slip/drop detection, and cooling I^2*t guard.
"""
from __future__ import annotations

import math
from pathlib import Path
import socket
import struct
import tempfile
import threading
import time

import rospy
from geometry_msgs.msg import PoseStamped
from mavros_msgs.msg import ExtendedState, State
from std_msgs.msg import Bool, Float64MultiArray, String
from std_srvs.srv import Trigger, TriggerResponse

from grab_sim2real.m2006_grasp_detector import (
    CurrentGraspConfig,
    M2006GraspDetector,
    SpoolMapper,
    SpoolMappingConfig,
)

PHASE_CODE_TO_STR = {
    0: 'STOP',
    1: 'OPEN',
    2: 'CLOSE',
    3: 'HOLD',
}


class SimplePID:
    def __init__(self, kp: float, ki: float = 0.0, kd: float = 0.0,
                 output_limit: float | None = None, integral_limit: float | None = None):
        self.kp = float(kp)
        self.ki = float(ki)
        self.kd = float(kd)
        self.output_limit = output_limit
        self.integral_limit = integral_limit
        self.reset()

    def reset(self):
        self.integral = 0.0
        self.prev_error = 0.0
        self.first_run = True

    def update(self, error: float, dt: float, *, output_limit: float | None = None) -> float:
        if dt <= 0.0:
            return 0.0
        lim = self.output_limit if output_limit is None else float(output_limit)
        p = self.kp * error
        candidate_i = self.integral + error * dt
        if self.integral_limit is not None:
            candidate_i = max(-self.integral_limit, min(self.integral_limit, candidate_i))
        d = 0.0 if self.first_run else (error - self.prev_error) / dt
        self.first_run = False
        self.prev_error = error
        raw_out = p + self.ki * candidate_i + self.kd * d
        if lim is not None:
            clamped = max(-lim, min(lim, raw_out))
            # Anti-windup: freeze integration when saturated in the same direction
            if abs(raw_out) <= lim or (error * candidate_i < 0.0):
                self.integral = candidate_i
            return clamped
        self.integral = candidate_i
        return raw_out


class M2006ActuatorNode:
    CLOSE_SEEK_SPEED_M_S = 0.06
    DEFAULT_HOME_GAP_TOLERANCE_M = 0.01
    HOME_MOCAP_LOSS_GRACE_S = 0.5
    AUTO_HOME_RETRY_DELAY_S = 1.5
    AUTO_HOME_MAX_ATTEMPTS = 3

    def __init__(self):
        rospy.init_node('m2006_actuator_node')
        acfg = rospy.get_param('~actuator', {})

        def _p(key, default):
            return rospy.get_param('~' + key, acfg.get(key, default))

        self.can_interface = str(_p('can_interface', 'can0'))
        self.motor_id = int(_p('motor_id', 1))
        if not 1 <= self.motor_id <= 8:
            raise ValueError('motor_id must be in 1..8')
        self.command_can_id = 0x200 if self.motor_id <= 4 else 0x1FF
        self.feedback_can_id = 0x200 + self.motor_id
        self.dry_run_sim = bool(_p('dry_run_sim', False))
        self.auto_zero_on_first_feedback = bool(_p('auto_zero_on_first_feedback', False))
        self.auto_home_in_air = bool(_p('auto_home_in_air', True))
        self.active_zero_hold = bool(_p('active_zero_hold', True))
        self.home_max_current_raw = int(_p('home_max_current_raw', 2400))
        self.home_timeout_s = float(_p('home_timeout_s', 12.0))
        self.home_gap_tolerance_m = float(_p('home_gap_tolerance_m', self.DEFAULT_HOME_GAP_TOLERANCE_M))
        self.home_reference = Path(str(_p(
            'home_gap_reference_path', '~/.ros/m2006_open_gap_m'))).expanduser()
        configured_gap = _p('home_open_gap_m', None)
        self.configured_home_gap_m = None if configured_gap is None else float(configured_gap)
        if self.configured_home_gap_m is not None and not 0 < self.configured_home_gap_m < math.inf:
            raise ValueError('home_open_gap_m must be finite and positive')
        self.home_gap_m = self._read_home_gap()
        if not (0 < self.home_max_current_raw <= 2400 and 0 < self.home_timeout_s < math.inf
                and 0 < self.home_gap_tolerance_m < math.inf):
            raise ValueError('Invalid mocap homing limits')
        self.control_hz = float(_p('control_hz', 100.0))
        self.can_timeout_s = float(_p('can_timeout_s', 0.20))
        self.cmd_timeout_s = float(_p('cmd_timeout_s', 0.25))
        self.max_output_rpm = float(_p('max_output_rpm', 250.0))
        self.max_open_rpm = min(self.max_output_rpm, float(_p('max_open_rpm', self.max_output_rpm)))

        delta_max = _p('delta_max_m', None)
        empty_close = _p('empty_close_delta_m', delta_max)
        spool_cfg = SpoolMappingConfig(
            calibrated=bool(_p('calibrated', False)),
            gear_ratio=float(_p('gear_ratio', 36.0)),
            spool_radius_m=(None if _p('spool_radius_m', None) is None else float(_p('spool_radius_m', None))),
            direction=int(_p('direction', 1)),
            delta_max_m=(None if delta_max is None else float(delta_max)),
            empty_close_delta_m=(None if empty_close is None else float(empty_close)),
            v_max_m_s=(None if _p('v_max_m_s', None) is None else float(_p('v_max_m_s', None))),
        )
        self.mapper = SpoolMapper(spool_cfg)
        fast_close = _p('fast_close_delta_m', None)
        if _p('grasp_confirm_mode', None) == 'current':
            fast_close = None
        self.fast_close_delta_m = None if fast_close is None else float(fast_close)
        if self.fast_close_delta_m is not None and (
            delta_max is None or empty_close is None
            or not 0. < self.fast_close_delta_m < min(float(delta_max), float(empty_close))
        ):
            raise ValueError('fast_close_delta_m must be below the calibrated closing limit')

        gcfg = acfg.get('current_grasp', {}) if isinstance(acfg, dict) else {}

        def _gp(key, default):
            return rospy.get_param('~current_grasp/' + key, gcfg.get(key, default))

        det_cfg = CurrentGraspConfig(
            lpf_cutoff_hz=float(_gp('lpf_cutoff_hz', 15.0)),
            coulomb_friction_amp=float(_gp('coulomb_friction_amp', 0.25)),
            viscous_amp_per_m_s=float(_gp('viscous_amp_per_m_s', 0.80)),
            empty_baseline_deg_knots=tuple(_gp('empty_baseline_deg_knots', [0.0, 100.0, 252.9, 434.4, 670.7])),
            empty_baseline_amp_knots=tuple(_gp('empty_baseline_amp_knots', [0.05, 0.48, 0.56, 0.82, 1.93])),
            startup_blanking_s=float(_gp('startup_blanking_s', 0.07)),
            contact_current_thresh_amp=float(_gp('contact_current_thresh_amp', 0.70)),
            min_absolute_current_amp=float(_gp('min_absolute_current_amp', 1.05)),
            release_current_hysteresis_amp=float(_gp('release_current_hysteresis_amp', 0.45)),
            stall_speed_thresh_m_s=float(_gp('stall_speed_thresh_m_s', 0.035)),
            contact_delta_min_m=float(_gp('contact_delta_min_m', 0.015)),
            empty_close_delta_m=float(empty_close if empty_close is not None else 0.1768),
            empty_stroke_margin_m=float(_gp('empty_stroke_margin_m', 0.011)),
            confirm_hold_s=float(_gp('confirm_hold_s', 0.06)),
            drop_current_thresh_amp=float(_gp('drop_current_thresh_amp', 0.95)),
            slip_stroke_margin_m=float(_gp('slip_stroke_margin_m', 0.008)),
            drop_confirm_s=float(_gp('drop_confirm_s', 0.12)),
            max_close_current_raw=int(_gp('max_close_current_raw', 5000)),
            hold_current_raw=int(_gp('hold_current_raw', 2600)),
            open_current_raw=int(_gp('open_current_raw', 2500)),
            thermal_tau_s=float(_gp('thermal_tau_s', 15.0)),
            thermal_limit_a2s=float(_gp('thermal_limit_a2s', 110.0)),
        )
        self.detector = M2006GraspDetector(det_cfg, direction=spool_cfg.direction)

        self.pos_pid = SimplePID(
            kp=float(_p('pos_kp', 80.0)),
            ki=0.0,
            kd=float(_p('pos_kd', 1.0)),
            output_limit=self.max_output_rpm,
        )
        self.speed_pid = SimplePID(
            kp=float(_p('speed_kp', 8.0)),
            ki=float(_p('speed_ki', 0.2)),
            kd=0.0,
            output_limit=float(det_cfg.max_close_current_raw),
            integral_limit=8000.0,  # Bounds accumulated RPM error, in RPM-seconds.
        )
        self.command_mode = str(_p('command_mode', 'velocity'))

        self._lock = threading.Lock()
        self._can_tx_lock = threading.Lock()
        self.armed = False
        self.in_air = False
        self.last_px4_state_mono = -math.inf
        self.last_extended_state_mono = -math.inf
        self.auto_home_attempts = 0
        self.auto_home_retry_at = -math.inf
        self.tip_poses = {}
        self.encoder_raw = 0
        self.net_counts = 0
        self.motor_speed_rpm = 0
        self.current_raw = 0
        self.last_feedback_mono = 0.0

        self.cmd_delta_m = 0.0
        self.cmd_delta_dot_m_s = 0.0
        self.cmd_phase = 'STOP'
        self.last_control_phase = 'STOP'
        self.last_cmd_mono = 0.0
        self.homing_stage = 'NONE'
        self.homing_in_air = False
        self.homing_automatic = False
        self.homing_start_mono = 0.0
        self.homing_stable_since = None
        self.homing_mocap_lost_since = None

        self.sock: socket.socket | None = None
        self._running = True
        self._rx_thread: threading.Thread | None = None
        if not self.dry_run_sim:
            self._open_can()
        else:
            self.mapper.unwrapper.set_zero_here(0)
            self.last_feedback_mono = time.monotonic()

        self.state_pub = rospy.Publisher('/grab_sim2real/actuator_state', Float64MultiArray, queue_size=10)
        self.grasp_pub = rospy.Publisher('/grab_sim2real/grasp_detected', Bool, queue_size=10)
        self.status_pub = rospy.Publisher('/grab_sim2real/actuator_status', String, queue_size=10)

        rospy.Subscriber('/grab_sim2real/actuator_cmd', Float64MultiArray, self._cmd_cb,
                         queue_size=10, tcp_nodelay=True)
        rospy.Subscriber('/mavros/state', State, self._mavros_state_cb, queue_size=5)
        rospy.Subscriber('/mavros/extended_state', ExtendedState, self._extended_state_cb, queue_size=5)
        self.zero_srv = rospy.Service('/grab_sim2real/zero_actuator', Trigger, self._handle_zero)
        self.home_srv = rospy.Service('/grab_sim2real/home_actuator', Trigger, self._handle_home)
        self.teach_srv = rospy.Service('/grab_sim2real/teach_open_gap', Trigger, self._handle_teach_gap)
        self.tip_subs = [
            rospy.Subscriber(str(_p(f'home_{side}_tip_topic', f'/vrpn_client_node/tip{side}/pose')),
                             PoseStamped, self._tip_pose_cb, callback_args=side, queue_size=1,
                             tcp_nodelay=True)
            for side in ('left', 'right')
        ]

        self._control_timer = rospy.Timer(rospy.Duration(1.0 / self.control_hz), self._control_tick)
        rospy.on_shutdown(self._shutdown)
        rospy.loginfo(
            'm2006_actuator_node started (can=%s id=%d calibrated=%s dry_run=%s)',
            self.can_interface, self.motor_id, spool_cfg.is_valid(), self.dry_run_sim,
        )

    def _open_can(self):
        try:
            self.sock = socket.socket(socket.AF_CAN, socket.SOCK_RAW, socket.CAN_RAW)
            self.sock.bind((self.can_interface,))
            self.sock.settimeout(0.05)
            self._rx_thread = threading.Thread(target=self._rx_loop, daemon=True)
            self._rx_thread.start()
        except OSError as exc:
            rospy.logerr('Failed to open SocketCAN %s: %s (actuator locked safe)', self.can_interface, exc)
            self.sock = None

    def _send_current_raw(self, current_cmd: int, *, shutting_down: bool = False):
        cmd = int(max(-10000, min(10000, current_cmd)))
        slots = [0, 0, 0, 0]
        slots[(self.motor_id - 1) % 4] = cmd
        payload = struct.pack('>hhhh', *slots)
        frame = struct.pack('=IB3x8s', self.command_can_id, 8, payload)
        with self._can_tx_lock:
            if self.sock is None or (not self._running and not shutting_down):
                return
            try:
                self.sock.send(frame)
            except OSError as exc:
                rospy.logwarn_throttle(1.0, 'SocketCAN send failed on %s: %s', self.can_interface, exc)

    def _rx_loop(self):
        while self._running and not rospy.is_shutdown():
            if self.sock is None:
                time.sleep(0.1)
                continue
            try:
                frame = self.sock.recv(16)
            except socket.timeout:
                continue
            except OSError:
                continue
            if len(frame) < 16:
                continue
            can_id, dlc, data = struct.unpack('=IB3x8s', frame[:16])
            # Reject error or RTR frames; note Orin NX custom gs_usb_5.10 driver leaves
            # `cf->can_dlc == 0` (`can_frame_set_cc_len` no-op in compat_5_10.h) while
            # still populating all 8 payload bytes, so accept dlc == 0 as well as >= 6.
            if can_id & (socket.CAN_ERR_FLAG | socket.CAN_RTR_FLAG):
                continue
            if (can_id & socket.CAN_EFF_MASK) != self.feedback_can_id or (dlc != 0 and dlc < 6):
                continue
            enc, speed_rpm, cur_raw = struct.unpack('>Hhh', data[0:6])
            with self._lock:
                now = time.monotonic()
                first = not self.mapper.unwrapper.initialized
                if not first and now - self.last_feedback_mono > self.can_timeout_s:
                    self.mapper.unwrapper.homed = False
                    if self.homing_stage == 'MOCAP_GAP':
                        self._abort_mocap_home_locked('feedback_error', now, 'CAN feedback interrupted')
                    self.last_cmd_mono = -math.inf
                self.encoder_raw = enc
                self.net_counts = self.mapper.unwrapper.update(enc)
                if first and self.auto_zero_on_first_feedback and not self.armed:
                    self.mapper.unwrapper.set_zero_here(enc)
                    self.net_counts = 0
                self.motor_speed_rpm = speed_rpm
                self.current_raw = cur_raw
                self.last_feedback_mono = now

    def _mavros_state_cb(self, msg: State):
        with self._lock:
            self.armed = bool(msg.armed)
            self.last_px4_state_mono = time.monotonic() if msg.connected else -math.inf

    def _extended_state_cb(self, msg: ExtendedState):
        with self._lock:
            self.in_air = (msg.landed_state == ExtendedState.LANDED_STATE_IN_AIR)
            self.last_extended_state_mono = time.monotonic()
            if msg.landed_state == ExtendedState.LANDED_STATE_ON_GROUND:
                self.auto_home_attempts = 0
                self.auto_home_retry_at = -math.inf

    def _handle_zero(self, _req) -> TriggerResponse:
        with self._lock:
            if self.armed:
                return TriggerResponse(success=False, message='Refusing to zero M2006 while UAV is ARMED!')
            alive = (time.monotonic() - self.last_feedback_mono) <= self.can_timeout_s
            if not alive and not self.dry_run_sim:
                return TriggerResponse(success=False, message='No active CAN feedback from M2006/C610')
            if self.homing_stage != 'NONE':
                return TriggerResponse(success=False, message='Homing already active')
            self.mapper.unwrapper.set_zero_here(self.encoder_raw)
            self.net_counts = 0
            self.homing_stage = 'NONE'
            self.pos_pid.reset()
            self.speed_pid.reset()
            self.detector.reset(preserve_thermal=True)
        return TriggerResponse(success=True, message='M2006 current open position set as delta=0.0 m')

    def _read_home_gap(self):
        try:
            gap = float(self.home_reference.read_text(encoding='utf-8'))
            if not math.isfinite(gap) or gap <= 0:
                raise ValueError('expected a positive finite gap')
            return gap
        except FileNotFoundError:
            return self.configured_home_gap_m
        except (OSError, ValueError) as exc:
            rospy.logwarn('Cannot read open-gap reference %s: %s', self.home_reference, exc)
            return None

    def _tip_pose_cb(self, msg, side):
        pos = msg.pose.position
        with self._lock:
            self.tip_poses[side] = (
                (pos.x, pos.y, pos.z), msg.header.frame_id, msg.header.stamp.to_sec(), time.monotonic())

    def _mocap_gap(self, now):
        # Marker-center separation is invariant to the shared world frame.
        if len(self.tip_poses) != 2:
            return None
        left, right = self.tip_poses['left'], self.tip_poses['right']
        ros_now = rospy.Time.now().to_sec()
        if (not left[1] or left[1] != right[1] or abs(left[2] - right[2]) > 0.04
                or any(tip[2] <= 0 or not -0.05 <= ros_now - tip[2] <= 0.2
                       or now - tip[3] > 0.2 for tip in (left, right))):
            return None
        gap = math.dist(left[0], right[0])
        return gap if math.isfinite(gap) and gap > 0 else None

    def _in_air_fresh(self, now):
        return self.in_air and now - self.last_extended_state_mono <= 1.0

    def _home_feedback_error(self, now, *, in_air=False):
        if now - self.last_px4_state_mono > 2.0:
            return 'Requires a connected PX4'
        if in_air:
            if not self.armed or not self._in_air_fresh(now):
                return 'Requires armed PX4 and fresh IN_AIR state'
        elif self.armed or self._in_air_fresh(now):
            return 'Requires disarmed PX4 on the ground'
        if self.dry_run_sim or now - self.last_feedback_mono > self.can_timeout_s:
            return 'No live CAN feedback from M2006/C610'
        if not self.mapper.cfg.is_valid():
            return 'Actuator parameters not calibrated'
        return None

    def _handle_teach_gap(self, _req):
        with self._lock:
            now = time.monotonic()
            error = self._home_feedback_error(now)
            if error or self.homing_stage != 'NONE':
                return TriggerResponse(success=False, message=error or 'Homing already active')
            gap = self._mocap_gap(now)
            if gap is None or abs(self.motor_speed_rpm / self.mapper.cfg.gear_ratio) > 3.0:
                return TriggerResponse(success=False, message='Need synchronized tip poses with jaws still at known zero')
            temporary = None
            try:
                self.home_reference.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                                 dir=self.home_reference.parent, delete=False) as output:
                    temporary = Path(output.name)
                    output.write(f'{gap:.9f}\n')
                temporary.replace(self.home_reference)
            except OSError as exc:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
                return TriggerResponse(success=False, message=f'Cannot save open-gap reference: {exc}')
            self.home_gap_m = gap
        return TriggerResponse(success=True, message=f'Saved nominal mocap marker separation {gap:.4f} m')

    def _start_mocap_home_locked(self, now, *, in_air, automatic=False):
        error = self._home_feedback_error(now, in_air=in_air)
        if error or self.homing_stage != 'NONE':
            return False, error or 'Homing already active'
        if (self.detector.state == M2006GraspDetector.STATE_CONFIRMED
                or (in_air and self.cmd_phase != 'STOP' and now - self.last_cmd_mono <= self.cmd_timeout_s)):
            return False, 'Requires an idle, empty actuator'
        if self.detector.state == M2006GraspDetector.STATE_THERMAL_FAULT:
            return False, 'Actuator thermal fault'
        if self.home_gap_m is None:
            return False, 'Set known open zero and call /grab_sim2real/teach_open_gap first'
        if self._mocap_gap(now) is None:
            return False, 'Need fresh synchronized left/right tip poses'
        # Track relative travel during homing without declaring a physical zero.
        self.mapper.unwrapper.set_zero_here(self.encoder_raw)
        self.mapper.unwrapper.homed = False
        self.net_counts = 0
        self.homing_stage = 'MOCAP_GAP'
        self.homing_in_air = in_air
        self.homing_automatic = automatic
        if automatic:
            self.auto_home_attempts += 1
        if in_air:
            self.auto_home_retry_at = math.inf
        self.homing_start_mono = now
        self.homing_stable_since = None
        self.homing_mocap_lost_since = None
        self.last_cmd_mono = -math.inf
        self.pos_pid.reset()
        self.speed_pid.reset()
        self.detector.reset(preserve_thermal=True)
        return True, 'Started mocap open-gap homing (ensure jaws are EMPTY)'

    def _handle_home(self, _req):
        with self._lock:
            ok, msg = self._start_mocap_home_locked(time.monotonic(), in_air=self.armed)
        return TriggerResponse(success=ok, message=msg)

    def _abort_mocap_home_locked(self, reason, now, detail=None):
        self.homing_stage = 'NONE'
        self.homing_stable_since = None
        self.homing_mocap_lost_since = None
        self.speed_pid.reset()
        self._send_current_raw(0)
        rospy.logerr('M2006 mocap homing aborted: %s%s', reason, f' ({detail})' if detail else '')
        self.status_pub.publish(String(data='HOMING_MOCAP_ABORTED'))
        if (self.homing_automatic and reason in ('mocap_lost', 'feedback_error')
                and self.auto_home_attempts < self.AUTO_HOME_MAX_ATTEMPTS
                and self.armed and self._in_air_fresh(now)
                and not self.mapper.unwrapper.jump_fault
                and self.detector.state != M2006GraspDetector.STATE_THERMAL_FAULT):
            self.auto_home_retry_at = now + self.AUTO_HOME_RETRY_DELAY_S
            rospy.loginfo('M2006 auto-homing retry %d/%d eligible in %.1f s',
                          self.auto_home_attempts + 1, self.AUTO_HOME_MAX_ATTEMPTS,
                          self.AUTO_HOME_RETRY_DELAY_S)

    def _step_mocap_home(self, dt):
        with self._lock:
            if self.homing_stage != 'MOCAP_GAP':
                return
            now = time.monotonic()
            output_rpm = self.motor_speed_rpm / self.mapper.cfg.gear_ratio
            snap = self.detector.update(stamp_s=now, current_raw=self.current_raw, delta_m=0.0,
                                        delta_dot_m_s=0.0, phase_cmd='STOP')
            failure = self._home_feedback_error(now, in_air=self.homing_in_air)
            jump_fault = self.mapper.unwrapper.jump_fault
            self._publish_actuator_state(0.0, 0.0, snap, fault=bool(failure) or snap.thermal_fault or jump_fault,
                                         ready=False)
            if snap.thermal_fault:
                self._abort_mocap_home_locked('thermal_fault', now)
                return
            if jump_fault:
                self._abort_mocap_home_locked('jump_fault', now)
                return
            if failure:
                self._abort_mocap_home_locked('feedback_error', now, failure)
                return
            if abs(self.mapper.counts_to_delta_m(self.net_counts)) > self.mapper.cfg.delta_max_m:
                self._abort_mocap_home_locked('travel_limit', now)
                return
            if now - self.homing_start_mono > self.home_timeout_s:
                self._abort_mocap_home_locked('timeout', now)
                return

            gap = self._mocap_gap(now)
            if gap is None:
                if self.homing_mocap_lost_since is None:
                    self.homing_mocap_lost_since = now
                if now - self.homing_mocap_lost_since > self.HOME_MOCAP_LOSS_GRACE_S:
                    self._abort_mocap_home_locked('mocap_lost', now)
                    return
                self.homing_stable_since = None
                self.speed_pid.reset()
                self._send_current_raw(0)
                self.status_pub.publish(String(data='HOMING_MOCAP_WAITING_FOR_POSES'))
                return

            self.homing_mocap_lost_since = None
            error = gap - self.home_gap_m
            in_tolerance = abs(error) <= self.home_gap_tolerance_m
            if in_tolerance and abs(output_rpm) <= 3.0:
                if self.homing_stable_since is None:
                    self.homing_stable_since = now
                elif now - self.homing_stable_since >= 0.25:
                    self.mapper.unwrapper.set_zero_here(self.encoder_raw)
                    self.net_counts = 0
                    self.homing_stage = 'NONE'
                    self.pos_pid.reset()
                    self.speed_pid.reset()
                    self.detector.reset(preserve_thermal=True)
                    self._send_current_raw(0)
                    rospy.loginfo('M2006 mocap homing complete: marker separation %.4f m', gap)
                    return
            else:
                self.homing_stable_since = None
            if in_tolerance:
                # Drop the approach integral and brake without building a new bias.
                self.speed_pid.reset()
                current = max(-self.home_max_current_raw,
                              min(self.home_max_current_raw, -self.speed_pid.kp * output_rpm))
            else:
                # Keep enough speed demand to break static friction near the deadband.
                approach_rpm = min(30.0, max(18.0, 1200.0 * abs(error)))
                target_rpm = self.mapper.cfg.direction * math.copysign(approach_rpm, error)
                current = self.speed_pid.update(
                    target_rpm - output_rpm, dt, output_limit=self.home_max_current_raw,
                )
            self._send_current_raw(int(round(current)))
            self.status_pub.publish(String(data=f'HOMING_MOCAP(gap={gap:.4f}m,error={error:+.4f}m)'))

    def _cmd_cb(self, msg: Float64MultiArray):
        if len(msg.data) < 5:
            return
        d_target, d_dot, _gap, clamping, loaded = msg.data[:5]
        if not (math.isfinite(d_target) and math.isfinite(d_dot)):
            return
        if len(msg.data) >= 6 and math.isfinite(msg.data[5]):
            phase_str = PHASE_CODE_TO_STR.get(int(round(msg.data[5])), 'OPEN')
        else:
            phase_str = 'HOLD' if loaded > 0.5 else ('CLOSE' if clamping > 0.5 else 'OPEN')
        with self._lock:
            if self.homing_stage != 'NONE':
                return
            self.cmd_delta_m = float(d_target)
            self.cmd_delta_dot_m_s = float(d_dot)
            self.cmd_phase = phase_str
            self.last_cmd_mono = time.monotonic()

    def _control_tick(self, _event):
        now_mono = time.monotonic()
        dt = 1.0 / self.control_hz

        with self._lock:
            if (self.auto_home_in_air and self.armed and self._in_air_fresh(now_mono)
                    and not self.mapper.unwrapper.homed and not self.mapper.unwrapper.jump_fault
                    and self.homing_stage == 'NONE' and now_mono >= self.auto_home_retry_at):
                ok, msg = self._start_mocap_home_locked(now_mono, in_air=True, automatic=True)
                if ok:
                    rospy.loginfo('Auto-triggered in-air M2006 mocap homing')
                else:
                    rospy.logwarn_throttle(5.0, 'Waiting for in-air M2006 auto-homing: %s', msg)
            homing = self.homing_stage == 'MOCAP_GAP'
            can_alive = self.dry_run_sim or ((now_mono - self.last_feedback_mono) <= self.can_timeout_s)
            calibrated = self.mapper.cfg.is_valid()
            homed = self.mapper.unwrapper.homed
            jump_fault = self.mapper.unwrapper.jump_fault
            net_counts = self.net_counts
            motor_rpm = self.motor_speed_rpm
            cur_raw = self.current_raw
            cmd_fresh = (now_mono - self.last_cmd_mono) <= self.cmd_timeout_s
            target_delta = self.cmd_delta_m
            target_rate = self.cmd_delta_dot_m_s
            phase_cmd = self.cmd_phase

        if homing:
            self._step_mocap_home(dt)
            return

        output_deg = math.degrees(self.mapper.counts_to_output_rad(net_counts))
        output_rpm = float(motor_rpm) / float(self.mapper.cfg.gear_ratio)
        if calibrated:
            delta_m = self.mapper.counts_to_delta_m(net_counts)
            delta_dot = self.mapper.motor_rpm_to_delta_dot_m_s(motor_rpm)
        else:
            delta_m = 0.0
            delta_dot = 0.0

        # A planner-authorized HOLD also protects a payload during mocap verification.
        hold_on_timeout = phase_cmd == 'HOLD' or (
            phase_cmd != 'STOP' and self.detector.state == M2006GraspDetector.STATE_CONFIRMED
        )
        effective_phase = phase_cmd if cmd_fresh else ('HOLD' if hold_on_timeout else 'STOP')
        snap = self.detector.update(
            stamp_s=now_mono,
            current_raw=cur_raw,
            delta_m=delta_m,
            delta_dot_m_s=delta_dot,
            phase_cmd=effective_phase,
            output_deg=output_deg,
        )

        hardware_fault = (not can_alive) or jump_fault or snap.thermal_fault
        ready = calibrated and homed and (not hardware_fault)

        if effective_phase != self.last_control_phase:
            self.pos_pid.reset()
            if effective_phase in ('OPEN', 'STOP'):
                self.speed_pid.reset()
            self.last_control_phase = effective_phase

        current_out = 0
        if ready and effective_phase != 'STOP' and not snap.empty_limit:
            max_delta = float(self.mapper.cfg.delta_max_m)
            safe_target_delta = max(0.0, min(max_delta, target_delta))
            current_limit = snap.allowed_current_raw
            direction = self.mapper.cfg.direction
            gripping = snap.confirmed or effective_phase in ('CLOSE', 'HOLD')
            close_limit = min(max_delta, self.detector.cfg.empty_close_delta_m)
            contact = snap.confirmed or snap.state == M2006GraspDetector.STATE_CANDIDATE

            if gripping and delta_m >= close_limit:
                self.pos_pid.reset()
                self.speed_pid.reset()
            elif contact or effective_phase == 'HOLD':
                # Keep the calibrated closing torque through debounce and the handoff to HOLD.
                self.pos_pid.reset()
                self.speed_pid.reset()
                current_out = direction * self.detector.cfg.hold_current_raw
            else:
                # In velocity-mode OPEN, the planner rate already includes
                # position feedback and braking at the entry opening limit.
                rpm_cmd = self.mapper.delta_dot_to_output_rpm(target_rate)
                fast_close = self.fast_close_delta_m if effective_phase == 'CLOSE' else None
                if fast_close is not None:
                    safe_target_delta = min(close_limit, max(safe_target_delta, fast_close))
                near_close_target = effective_phase == 'CLOSE' and delta_m >= safe_target_delta - .002
                if near_close_target:
                    # Replace the tracking loop near contact so planner feedforward cannot overdrive the grip.
                    seek_rate = min(self.CLOSE_SEEK_SPEED_M_S, self.mapper.cfg.v_max_m_s)
                    rpm_cmd = self.mapper.delta_dot_to_output_rpm(seek_rate)
                    current_limit = min(current_limit, self.detector.cfg.hold_current_raw)
                    self.pos_pid.reset()
                elif fast_close is not None and delta_m < fast_close - .002:
                    rpm_cmd = self.mapper.delta_dot_to_output_rpm(self.mapper.cfg.v_max_m_s)
                elif effective_phase == 'CLOSE' or self.command_mode == 'position':
                    pos_rad = self.mapper.counts_to_output_rad(net_counts)
                    target_rad = self.mapper.delta_to_output_rad(safe_target_delta)
                    rpm_position = self.pos_pid.update(target_rad - pos_rad, dt)
                    rpm_cmd = rpm_cmd + rpm_position if effective_phase == 'CLOSE' else rpm_position
                if effective_phase == 'CLOSE':
                    rpm_cmd = direction * max(0.0, rpm_cmd * direction)
                rpm_limit = self.max_open_rpm if effective_phase == 'OPEN' else self.max_output_rpm
                rpm_cmd = max(-rpm_limit, min(rpm_limit, rpm_cmd))
                closing_rpm = rpm_cmd * direction
                if (delta_m >= max_delta and closing_rpm > 0.0) or (delta_m <= 0.0 and closing_rpm < 0.0):
                    rpm_cmd = 0.0
                    self.speed_pid.reset()
                rpm_error = rpm_cmd - output_rpm
                current = self.speed_pid.update(rpm_error, dt, output_limit=current_limit)
                if effective_phase == 'CLOSE':
                    if near_close_target and rpm_error * direction <= 0.0:
                        current = 0.0
                        self.speed_pid.reset()
                    elif near_close_target and delta_dot <= .005:
                        current = direction * current_limit
                    else:
                        current = direction * max(0.0, current * direction)
                current_out = int(round(current))
        elif ready and effective_phase == 'STOP' and self.active_zero_hold:
            # STOP clears the grasp detector and returns to the calibrated zero with bounded current.
            pos_rad = self.mapper.counts_to_output_rad(net_counts)
            rpm_cmd = max(-100.0, min(100.0, self.pos_pid.update(-pos_rad, dt)))
            current_out = int(round(self.speed_pid.update(
                rpm_cmd - output_rpm, dt, output_limit=1600,
            )))
        else:
            self.pos_pid.reset()
            self.speed_pid.reset()

        with self._lock:
            if self.homing_stage != 'NONE':
                return
            self._send_current_raw(current_out if self.mapper.unwrapper.homed else 0)

        self._publish_actuator_state(delta_m, delta_dot, snap, fault=hardware_fault, ready=ready)

        if not calibrated:
            status_text = 'UNCALIBRATED(locked)'
        elif not can_alive:
            status_text = 'CAN_OFFLINE'
        elif not homed:
            status_text = 'UNHOMED(call /grab_sim2real/home_actuator)'
        elif hardware_fault:
            status_text = f'FAULT({snap.state})'
        else:
            status_text = f'{snap.state}(d={delta_m:.3f}m,I={snap.filtered_current_amp:.2f}A,th={snap.thermal_ratio:.0%})'
        self.status_pub.publish(String(data=status_text))

    def _publish_actuator_state(self, delta_m, delta_dot, snap, *, fault, ready):
        self.state_pub.publish(Float64MultiArray(data=[
            float(delta_m),
            float(delta_dot),
            float(snap.filtered_current_amp),
            1.0 if snap.confirmed else 0.0,
            1.0 if snap.empty_limit else 0.0,
            1.0 if snap.load_lost else 0.0,
            1.0 if fault else 0.0,
            float(snap.thermal_ratio),
            1.0 if ready else 0.0,
        ]))
        self.grasp_pub.publish(Bool(data=snap.confirmed))

    def _shutdown(self):
        self._control_timer.shutdown()
        with self._can_tx_lock:
            if not self._running:
                return
            self._running = False
        for _ in range(5):
            self._send_current_raw(0, shutting_down=True)
            time.sleep(0.004)
        if self._rx_thread is not None:
            self._rx_thread.join()
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass


if __name__ == '__main__':
    try:
        M2006ActuatorNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
