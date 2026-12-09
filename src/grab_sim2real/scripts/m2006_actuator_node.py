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
import socket
import struct
import threading
import time

import rospy
from mavros_msgs.msg import State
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
        self.active_zero_hold = bool(_p('active_zero_hold', True))
        self.home_close_rpm = float(_p('home_close_rpm', 90.0))
        self.home_endstop_current_amp = float(_p('home_endstop_current_amp', 1.82))
        self.home_max_current_raw = int(_p('home_max_current_raw', 2400))
        self.home_timeout_s = float(_p('home_timeout_s', 4.5))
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
            integral_limit=8000.0,  # Allows up to 1.6 A steady elastic compensation without huge position droop
        )
        self.command_mode = str(_p('command_mode', 'velocity'))

        self._lock = threading.Lock()
        self._can_tx_lock = threading.Lock()
        self.armed = False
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
        self.homing_stage = 'NONE'  # 'NONE', 'SEEK_ENDSTOP', 'RETURN_ZERO'
        self.homing_start_mono = 0.0
        self.homing_stall_since: float | None = None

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
        self.zero_srv = rospy.Service('/grab_sim2real/zero_actuator', Trigger, self._handle_zero)
        self.home_srv = rospy.Service('/grab_sim2real/home_actuator', Trigger, self._handle_home)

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
                first = not self.mapper.unwrapper.initialized
                self.encoder_raw = enc
                self.net_counts = self.mapper.unwrapper.update(enc)
                if first and self.auto_zero_on_first_feedback and not self.armed:
                    self.mapper.unwrapper.set_zero_here(enc)
                    self.net_counts = 0
                self.motor_speed_rpm = speed_rpm
                self.current_raw = cur_raw
                self.last_feedback_mono = time.monotonic()

    def _mavros_state_cb(self, msg: State):
        with self._lock:
            self.armed = bool(msg.armed)

    def _handle_zero(self, _req) -> TriggerResponse:
        with self._lock:
            if self.armed:
                return TriggerResponse(success=False, message='Refusing to zero M2006 while UAV is ARMED!')
            alive = (time.monotonic() - self.last_feedback_mono) <= self.can_timeout_s
            if not alive and not self.dry_run_sim:
                return TriggerResponse(success=False, message='No active CAN feedback from M2006/C610')
            self.mapper.unwrapper.set_zero_here(self.encoder_raw)
            self.net_counts = 0
            self.homing_stage = 'NONE'
            self.pos_pid.reset()
            self.speed_pid.reset()
            self.detector.reset(preserve_thermal=True)
        return TriggerResponse(success=True, message='M2006 current open position set as delta=0.0 m')

    def _handle_home(self, _req) -> TriggerResponse:
        """Eliminate tensegrity 0-point drift by closing empty to 1.82A end-stop (+670.7 deg) and backing off to 0.0 deg."""
        with self._lock:
            if self.armed:
                return TriggerResponse(success=False, message='Refusing to home M2006 while UAV is ARMED!')
            if not self.mapper.cfg.is_valid():
                return TriggerResponse(success=False, message='Actuator parameters not calibrated')
            alive = (time.monotonic() - self.last_feedback_mono) <= self.can_timeout_s
            if not alive and not self.dry_run_sim:
                return TriggerResponse(success=False, message='No active CAN feedback from M2006/C610')
            self.homing_stage = 'SEEK_ENDSTOP'
            self.homing_start_mono = time.monotonic()
            self.homing_stall_since = None
            self.pos_pid.reset()
            self.speed_pid.reset()
            self.detector.reset(preserve_thermal=True)
        return TriggerResponse(
            success=True,
            message='Started empty-close homing: closing to 1.82A end-stop (+670.7 deg) then driving back to true 0.0 deg (ensure jaws are EMPTY!)',
        )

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
            self.cmd_delta_m = float(d_target)
            self.cmd_delta_dot_m_s = float(d_dot)
            self.cmd_phase = phase_str
            self.last_cmd_mono = time.monotonic()

    def _control_tick(self, _event):
        now_mono = time.monotonic()
        dt = 1.0 / self.control_hz

        with self._lock:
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
            homing_stage = self.homing_stage
            armed = self.armed

        if armed and homing_stage != 'NONE':
            with self._lock:
                self.homing_stage = 'NONE'
            homing_stage = 'NONE'

        output_deg = math.degrees(self.mapper.counts_to_output_rad(net_counts))
        output_rpm = float(motor_rpm) / float(self.mapper.cfg.gear_ratio)
        if calibrated:
            delta_m = self.mapper.counts_to_delta_m(net_counts)
            delta_dot = self.mapper.motor_rpm_to_delta_dot_m_s(motor_rpm)
        else:
            delta_m = 0.0
            delta_dot = 0.0

        # Handle non-blocking empty-endstop auto-homing state machine
        if homing_stage != 'NONE' and can_alive and calibrated:
            snap = self.detector.update(
                stamp_s=now_mono, current_raw=cur_raw, delta_m=delta_m,
                delta_dot_m_s=delta_dot, phase_cmd='STOP', output_deg=output_deg,
            )
            if (now_mono - self.homing_start_mono) > self.home_timeout_s:
                with self._lock:
                    self.homing_stage = 'NONE'
                self.pos_pid.reset()
                self.speed_pid.reset()
                self._send_current_raw(0)
                rospy.logerr('M2006 auto-homing timed out (> %.1f s)', self.home_timeout_s)
                return

            if homing_stage == 'SEEK_ENDSTOP':
                close_rpm = float(self.mapper.cfg.direction) * abs(self.home_close_rpm)
                current_out = int(round(self.speed_pid.update(
                    close_rpm - output_rpm, dt, output_limit=self.home_max_current_raw,
                )))
                self._send_current_raw(current_out)
                if (now_mono - self.homing_start_mono) > 0.20 and (
                    snap.filtered_current_amp >= self.home_endstop_current_amp
                    and abs(output_rpm) <= 4.0
                ):
                    if self.homing_stall_since is None:
                        self.homing_stall_since = now_mono
                    elif (now_mono - self.homing_stall_since) >= 0.15:
                        end_counts = self.mapper.delta_to_net_counts(float(self.mapper.cfg.empty_close_delta_m))
                        with self._lock:
                            self.mapper.unwrapper.anchor_at_net_counts(end_counts)
                            self.net_counts = end_counts
                            self.homing_stage = 'RETURN_ZERO'
                            self.homing_start_mono = now_mono
                        self.pos_pid.reset()
                        self.speed_pid.reset()
                        rospy.loginfo('M2006 homing anchored at empty end-stop (I=%.2f A); returning to true 0.0 deg',
                                      snap.filtered_current_amp)
                else:
                    self.homing_stall_since = None
                self.status_pub.publish(String(data=f'HOMING_CLOSE(I={snap.filtered_current_amp:.2f}A)'))
                return

            if homing_stage == 'RETURN_ZERO':
                pos_rad = self.mapper.counts_to_output_rad(net_counts)
                rpm_cmd = max(-140.0, min(140.0, self.pos_pid.update(0.0 - pos_rad, dt)))
                current_out = int(round(self.speed_pid.update(
                    rpm_cmd - output_rpm, dt, output_limit=2200,
                )))
                self._send_current_raw(current_out)
                if abs(math.degrees(pos_rad)) <= 3.0 and abs(output_rpm) <= 3.0:
                    with self._lock:
                        self.homing_stage = 'NONE'
                    self.pos_pid.reset()
                    self.speed_pid.reset()
                    rospy.loginfo('M2006 auto-homing complete: locked at true 0.0 deg!')
                self.status_pub.publish(String(data=f'HOMING_OPEN(deg={output_deg:.1f})'))
                return

        # If planner command timed out: hold grip if already confirmed, otherwise stop safely
        effective_phase = phase_cmd if cmd_fresh else ('HOLD' if self.detector.state == M2006GraspDetector.STATE_CONFIRMED else 'STOP')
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

            if snap.confirmed or effective_phase == 'HOLD':
                # Continuous hold: gentle positive closing bias capped at safe hold_current_raw
                rpm_cmd = 12.0 * self.mapper.cfg.direction
                current_limit = min(current_limit, self.detector.cfg.hold_current_raw)
            else:
                rpm_cmd = self.mapper.delta_dot_to_output_rpm(target_rate)
                if effective_phase == 'CLOSE' or self.command_mode == 'position':
                    pos_rad = self.mapper.counts_to_output_rad(net_counts)
                    target_rad = self.mapper.delta_to_output_rad(safe_target_delta)
                    rpm_position = self.pos_pid.update(target_rad - pos_rad, dt)
                    # Track the clamped planner position during CLOSE with its rate as feedforward.
                    rpm_cmd = rpm_cmd + rpm_position if effective_phase == 'CLOSE' else rpm_position
                rpm_limit = self.max_open_rpm if effective_phase == 'OPEN' else self.max_output_rpm
                rpm_cmd = max(-rpm_limit, min(rpm_limit, rpm_cmd))
            closing_rpm = rpm_cmd * self.mapper.cfg.direction
            if (delta_m >= max_delta and closing_rpm > 0.0) or (delta_m <= 0.0 and closing_rpm < 0.0):
                rpm_cmd = 0.0
                self.speed_pid.reset()
            current_out = int(round(self.speed_pid.update(
                rpm_cmd - output_rpm, dt, output_limit=current_limit,
            )))
        elif ready and effective_phase == 'STOP' and self.active_zero_hold and not snap.empty_limit:
            # Active zero-position hold while idle: prevents tensegrity shell & gearbox friction drift!
            # At 0 deg natural equilibrium, holding current is near 0.00~0.08 A (zero heating).
            pos_rad = self.mapper.counts_to_output_rad(net_counts)
            rpm_cmd = max(-100.0, min(100.0, self.pos_pid.update(0.0 - pos_rad, dt)))
            current_out = int(round(self.speed_pid.update(
                rpm_cmd - output_rpm, dt, output_limit=1600,
            )))
        else:
            self.pos_pid.reset()
            self.speed_pid.reset()

        self._send_current_raw(current_out)

        state_msg = Float64MultiArray()
        state_msg.data = [
            float(delta_m),
            float(delta_dot),
            float(snap.filtered_current_amp),
            1.0 if snap.confirmed else 0.0,
            1.0 if snap.empty_limit else 0.0,
            1.0 if snap.load_lost else 0.0,
            1.0 if hardware_fault else 0.0,
            float(snap.thermal_ratio),
            1.0 if ready else 0.0,
        ]
        self.state_pub.publish(state_msg)
        self.grasp_pub.publish(Bool(data=snap.confirmed))

        if not calibrated:
            status_text = 'UNCALIBRATED(locked)'
        elif not can_alive:
            status_text = 'CAN_OFFLINE'
        elif not homed:
            status_text = 'UNHOMED(call /grab_sim2real/zero_actuator)'
        elif hardware_fault:
            status_text = f'FAULT({snap.state})'
        else:
            status_text = f'{snap.state}(d={delta_m:.3f}m,I={snap.filtered_current_amp:.2f}A,th={snap.thermal_ratio:.0%})'
        self.status_pub.publish(String(data=status_text))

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
