"""Pure-Python runtime logic for the ROS 1 Noetic sim2real nodes.

Keeping planning, closed-loop grasp state machine, 9-point NMPC horizon
sampling, mocap target tracking, and CTBR residual gating decoupled from `rospy`
allows full unit & integration testing in any Python 3.8+ environment.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import math
from pathlib import Path
from time import perf_counter
import numpy as np

from .actuator_interface import ActuatorCommand, ActuatorConfig, ActuatorInterface
from .capture_dynamics import CaptureDynamics
from .ctbr_residual import OBS_SIZE, RATE_LIMIT, load_policy, observation
from .planning import rotz
from .thrust_residual import INCREMENT_LIMIT, THRUST_LIMIT

HORIZON_POINTS = 9
HORIZON_DT = 0.05


def target_pose_mismatch(center, yaw, planned_center, planned_yaw, *, limit_fraction=1.0):
    yaw_error = math.atan2(math.sin(yaw - planned_yaw), math.cos(yaw - planned_yaw))
    for name, error, limit, unit in (
        ('position', np.linalg.norm(np.asarray(center) - planned_center), 0.04, 'm'),
        ('yaw', abs(math.degrees(yaw_error)), 6.0, 'deg'),
    ):
        threshold = limit * limit_fraction
        if not error <= threshold:
            return f'target {name} drift {error:.4g} {unit} exceeds {threshold:.4g} {unit}'
    return None


def quaternion_to_rotation_matrix(x: float, y: float, z: float, w: float) -> np.ndarray:
    """Convert ROS (x, y, z, w) quaternion to a 3x3 body-to-world rotation matrix."""
    q = np.array([x, y, z, w], dtype=float)
    n = np.linalg.norm(q)
    if not np.isfinite(n) or n <= 1e-9:
        raise ValueError('Invalid quaternion')
    qx, qy, qz, qw = q / n
    return np.array([
        [1. - 2.*(qy*qy + qz*qz), 2.*(qx*qy - qz*qw),      2.*(qx*qz + qy*qw)],
        [2.*(qx*qy + qz*qw),      1. - 2.*(qx*qx + qz*qz), 2.*(qy*qz - qx*qw)],
        [2.*(qx*qz - qy*qw),      2.*(qy*qz + qx*qw),      1. - 2.*(qx*qx + qy*qy)],
    ], dtype=float)


def _extra_grasp_entry_distance_m(lead_speed_m_s: float) -> float:
    # Allow 200 ms of additional travel above the nominal low-speed window.
    return min(0.125, 0.20 * max(0.0, lead_speed_m_s - 0.55))


def check_dynamic_grasp_window(
    mission: GraspMission,
    pos_world,
    vel_world,
    body_rot: np.ndarray,
    delta_m: float,
    kinematics,
    *,
    contact_speed_m_s: float = 0.40,
    target_vel_world=(0.0, 0.0, 0.0),
    body_gyro_rad_s=(0.0, 0.0, 0.0),
    delta_dot_m_s: float = 0.0,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Check jaw-tip position and relative velocity at the planned contact center."""
    pos_w = np.asarray(pos_world, dtype=float)
    vel_w = np.asarray(vel_world, dtype=float)
    t_vel_w = np.asarray(target_vel_world, dtype=float)
    gyro_b = np.asarray(body_gyro_rad_s, dtype=float)

    target_rot = rotz(mission.yaw)
    tip_body = kinematics.tip_center_body(delta_m)
    tip_slope_body = kinematics.dtip_ddelta(delta_m).mean(axis=-2)

    r_tip_w = body_rot @ tip_body
    omega_w = body_rot @ gyro_b
    v_tip_w = vel_w + np.cross(omega_w, r_tip_w) + (body_rot @ tip_slope_body) * float(delta_dot_m_s)

    local_pos = target_rot.T @ (pos_w + r_tip_w - mission.contact_center)
    local_rel_vel = target_rot.T @ (v_tip_w - t_vel_w)

    lead_speed = max(float(contact_speed_m_s), float(local_rel_vel[0]))
    min_axial_pos = -0.095 - _extra_grasp_entry_distance_m(lead_speed)
    max_axial_speed = max(0.35, min(1.60, float(contact_speed_m_s) + 0.30))
    in_window = (
        min_axial_pos <= local_pos[0] <= 0.045
        and abs(local_pos[1]) < 0.055
        and abs(local_pos[2]) < 0.048
        and -0.03 <= local_rel_vel[0] <= max_axial_speed
        and abs(local_rel_vel[1]) < 0.22
        and abs(local_rel_vel[2]) < 0.25
    )
    return bool(in_window), local_pos, local_rel_vel


@dataclass(frozen=True)
class PlannerConfig:
    vehicle_mass_kg: float = 1.875
    payload_mass_kg: float = 0.30
    grasp_speed_m_s: float = 0.40
    approach_speed_limit_m_s: float = 1.20
    transfer_speed_limit_m_s: float = 0.80
    lift_through_speed_m_s: float = 0.25
    loaded_departure_forward_m: float = 0.35
    yaw_rate_limit_rad_s: float = 1.20
    table_height_m: float = 0.0
    box_half_size_m: tuple = (0.04, 0.04, 0.04)
    grip_friction: float = 1.1
    grip_stiffness: float = 300.0
    preload_force_n: float = 12.0
    flight_radius_m: float = 3.5
    require_grasp_confirmation: bool = True
    grasp_confirm_mode: str = 'current'
    mocap_close_hold_s: float = 0.15
    mocap_firm_delta_tolerance_m: float = 0.008
    mocap_lift_grace_s: float = 0.55
    mocap_min_rise_m: float = 0.04
    mocap_max_horizontal_distance_m: float = 0.18
    mocap_carry_vertical_m: float = 0.38
    mocap_loss_vertical_m: float = 0.40
    mocap_loss_debounce_s: float = 0.12
    miss_window_timeout_s: float = 0.45
    closure_timeout_s: float = 0.65
    tip_depth_m: float = 0.0
    mocap_min_clamp_delta_m: float | None = None
    transfer_acceleration_limit_m_s2: float = 1.20

    def __post_init__(self):
        if self.grasp_confirm_mode not in ('current', 'mocap_carry'):
            raise ValueError('grasp_confirm_mode must be current or mocap_carry')
        if not 0.0 < self.transfer_acceleration_limit_m_s2 < math.inf:
            raise ValueError('Transfer acceleration limit must be finite and positive')
        limits = (self.mocap_close_hold_s, self.mocap_firm_delta_tolerance_m,
                  self.mocap_lift_grace_s, self.mocap_min_rise_m,
                  self.mocap_max_horizontal_distance_m, self.mocap_carry_vertical_m,
                  self.mocap_loss_vertical_m, self.mocap_loss_debounce_s)
        if any(not (math.isfinite(value) and value > 0.) for value in limits):
            raise ValueError('Mocap carry thresholds must be finite and positive')
        if self.mocap_carry_vertical_m > self.mocap_loss_vertical_m:
            raise ValueError('Mocap carry vertical distance must not exceed the loss distance')
        if self.mocap_min_clamp_delta_m is not None and not 0. < self.mocap_min_clamp_delta_m < math.inf:
            raise ValueError('mocap_min_clamp_delta_m must be finite and positive')


class PlannerRuntime:
    """Generates, certificates, and executes closed-loop 5D MINCO grasp missions."""

    CRITICAL_VIOLATION_LIMITS = (
        'table_clearance_m',
        'winch_travel_m',
        'winch_speed_m_s',
        'minimum_thrust_m_s2',
        'maximum_thrust_m_s2',
        'approach_speed_m_s',
    )
    LIFT_BRIDGE_DURATION_S = 0.65

    def __init__(self, planner_cfg: PlannerConfig | None = None,
                 actuator_cfg: ActuatorConfig | None = None):
        self.cfg = PlannerConfig() if planner_cfg is None else planner_cfg
        if (self.cfg.grasp_confirm_mode == 'current' and actuator_cfg is not None
                and actuator_cfg.fast_close_delta_m is not None):
            actuator_cfg = replace(actuator_cfg, fast_close_delta_m=None)
        self.actuator = ActuatorInterface(actuator_cfg)
        self.mission: GraspMission | None = None
        self.hover_seed: JointOptPlan | None = None
        self.reset_execution_state()

    def reset_execution_state(self):
        self.exec_phase = 'idle'
        self.fail_reason = ''
        self.fail_hold_pos: np.ndarray | None = None
        self.fail_hold_yaw: float = 0.0
        self.lift_bridge: MinimumJerk | None = None
        self.lift_bridge_start_elapsed: float = 0.0
        self.lift_bridge_join_mission_t: float = 0.0
        self.time_shift_s: float = 0.0
        self.capture_delay_s: float = 0.0
        self.confirmed_latch = False
        self.mocap_clamp_since_s: float | None = None
        self.mocap_confirm_hold_pos: np.ndarray | None = None
        self.mocap_lift_started_s: float | None = None
        self.mocap_lift_z_bridge: MinimumJerk | None = None
        self.box_z0: float | None = None
        self.mocap_loss_since_s: float | None = None
        self.mocap_carry_pose_missing = False

    @property
    def hold_load(self) -> bool:
        return self.confirmed_latch or self.mocap_lift_started_s is not None

    def _fail(self, reason, pos_w, yaw_now):
        self.exec_phase = 'failed'
        self.fail_reason = reason
        self.fail_hold_pos = pos_w.copy()
        self.fail_hold_yaw = yaw_now

    def _mocap_carry_lost(self, t, box, pos_w):
        if t - self.mocap_lift_started_s < self.cfg.mocap_lift_grace_s:
            return False
        if self.confirmed_latch and box is None:
            # Only fresh box poses are evidence of separation after confirmed pickup.
            self.mocap_carry_pose_missing = True
            self.mocap_loss_since_s = None
            return False
        carried = False
        if box is not None and np.linalg.norm(box[:2] - pos_w[:2]) <= self.cfg.mocap_max_horizontal_distance_m:
            vertical_gap = pos_w[2] - box[2]
            if self.confirmed_latch:
                # Require relative proximity after pickup, with hysteresis for vertical motion.
                vertical_limit = (self.cfg.mocap_loss_vertical_m if self.mocap_loss_since_s is None
                                  else self.cfg.mocap_carry_vertical_m)
                carried = 0.0 <= vertical_gap <= vertical_limit
            else:
                # A box still on the table can be close to the jaws before pickup is confirmed.
                carried = (0.0 <= vertical_gap <= self.cfg.mocap_loss_vertical_m
                           and box[2] - self.box_z0 >= self.cfg.mocap_min_rise_m)
        if carried:
            self.confirmed_latch = True
            self.mocap_carry_pose_missing = False
            self.mocap_loss_since_s = None
        elif self.mocap_carry_pose_missing:
            return True
        elif self.mocap_loss_since_s is None:
            self.mocap_loss_since_s = t
        return self.mocap_loss_since_s is not None and t - self.mocap_loss_since_s >= self.cfg.mocap_loss_debounce_s

    def abort_mission(self, hold_pos=None, hold_yaw: float = 0.0, reason: str = 'aborted'):
        self.mission = None
        self.reset_execution_state()
        if hold_pos is not None:
            self.exec_phase = 'failed'
            self.fail_reason = str(reason)
            self.fail_hold_pos = np.asarray(hold_pos, dtype=float).copy()
            self.fail_hold_yaw = float(hold_yaw)

    def plan(self, start_pos, start_vel, box_center, box_yaw: float,
             delivery_goal, *, initial_yaw: float | None = None,
             delta0: float = 0.0, delta_dot0: float = 0.0,
             obstacles=(), enforce_calibration: bool = False, previous_hover: JointOptPlan | None = None) -> GraspMission:
        from .grasp_mission import plan_grasp_delivery
        if enforce_calibration:
            self.actuator.config.validate_ready_for_flight()
        obs_arr = np.asarray(obstacles, dtype=float)
        if obs_arr.size == 0:
            obs_arr = np.zeros((0, 2, 3), dtype=float)
        kin = self.actuator.kinematics
        d0 = float(np.clip(delta0, 0.0, kin.delta_max))
        dd0 = float(np.clip(delta_dot0, -kin.v_max, kin.v_max))

        def solve(**pickup_options):
            candidate = plan_grasp_delivery(
                np.asarray(start_pos, dtype=float),
                np.asarray(start_vel, dtype=float),
                np.asarray(box_center, dtype=float),
                float(box_yaw),
                np.asarray(delivery_goal, dtype=float),
                obstacles=obs_arr,
                table_height=self.cfg.table_height_m,
                box_half_size=tuple(self.cfg.box_half_size_m),
                tip_depth=self.cfg.tip_depth_m,
                preload_force=self.cfg.preload_force_n,
                transfer_speed_limit=self.cfg.transfer_speed_limit_m_s,
                transfer_acceleration_limit=self.cfg.transfer_acceleration_limit_m_s2,
                approach_speed_limit=self.cfg.approach_speed_limit_m_s,
                grip_friction=self.cfg.grip_friction,
                grip_stiffness=self.cfg.grip_stiffness,
                lift_through_speed=self.cfg.lift_through_speed_m_s,
                loaded_departure_forward=self.cfg.loaded_departure_forward_m,
                flight_radius=self.cfg.flight_radius_m,
                grasp_speed=self.cfg.grasp_speed_m_s,
                payload_mass=self.cfg.payload_mass_kg,
                vehicle_mass=self.cfg.vehicle_mass_kg,
                initial_yaw=initial_yaw,
                delta0=d0,
                delta_dot0=dd0,
                kinematics=kin,
                entry_gap_margin=self.actuator.config.entry_gap_margin_m,
                grip_compression=self.actuator.config.grip_compression_m,
                yaw_rate_limit=self.cfg.yaw_rate_limit_rad_s,
                **pickup_options,
            )
            violations = candidate.pickup.constraint_violations or {}
            bad = {k: violations[k] for k in self.CRITICAL_VIOLATION_LIMITS if violations.get(k, 0.0) >= 1e-3}
            if bad:
                raise ValueError(f'5D MINCO plan failed safety certificate: {bad}')
            return candidate

        started = perf_counter()
        candidate = None
        if (previous_hover is not None and not len(obs_arr) and previous_hover.constraint_violations
                and not target_pose_mismatch(box_center, box_yaw, previous_hover.grasp_center, previous_hover.yaw)):
            previous_report = previous_hover.constraint_violations
            try:
                repaired = solve(warm_start_params=previous_hover.warm_start_params,
                                 warm_contact_speed_violation=previous_report.get('contact_speed_m_s', 0.)+.001)
                # The hard certificate is rerun at the new boundary. Use the
                # full solve if the repair materially worsens any soft residual.
                if all(value <= previous_report.get(name, 0.) + (.025 if name == 'clamp_duration_s' else .001)
                       for name, value in repaired.pickup.constraint_violations.items()):
                    candidate = repaired
            except ValueError:
                pass
        if candidate is None:
            candidate = solve()
            self.hover_seed = candidate.pickup if candidate.approach is None and not len(obs_arr) else None
        else:
            # Keep the last full solution as a quality reference across repairs.
            self.hover_seed = previous_hover
        if previous_hover is not None:
            candidate.solve_time_ms = (perf_counter()-started)*1000.

        self.mission = candidate
        self.reset_execution_state()
        self.exec_phase = 'approach'
        return self.mission

    def sample_step(self, elapsed_s: float, measured_delta_m: float | None = None,
                    *, loaded_override: bool | None = None):
        """Nominal open-loop sampler (kept for offline verification and unit tests)."""
        if self.mission is None:
            raise RuntimeError('No active GraspMission planned')
        t = float(np.clip(elapsed_s, 0.0, self.mission.end_time))
        loaded = (t >= self.mission.firm_time) if loaded_override is None else bool(loaded_override)
        lift_allowed = bool(loaded) or (not self.cfg.require_grasp_confirmation) or (loaded_override is None)
        pos, vel, acc, yaw, yaw_rate = self.mission.execution_sample(t, lift_allowed=lift_allowed)
        clamping = bool(loaded) or (t >= self.mission.grasp_time - self.actuator.config.preclosure_lead_s)
        actuator_cmd: ActuatorCommand = self.actuator.compute_command(
            self.mission, t, measured_delta_m, clamping=clamping, loaded=loaded,
        )
        if t < self.mission.offset:
            phase = 'approach'
        elif t < self.mission.firm_time:
            phase = 'pickup'
        elif t < self.mission.transfer_time:
            phase = 'lift'
        else:
            phase = 'transfer'
        cmd = {
            'position': np.asarray(pos, dtype=float),
            'velocity': np.asarray(vel, dtype=float),
            'acceleration': np.asarray(acc, dtype=float),
            'yaw': float(yaw),
            'yaw_dot': float(yaw_rate),
            'phase': phase,
            'finished': bool(elapsed_s >= self.mission.end_time),
        }
        return cmd, actuator_cmd

    def _build_lift_bridge(self, elapsed_s: float, pos_now, vel_now):
        """Construct a smooth C2 minimum-jerk bridge from current state into loaded climb."""
        from .minco import MinimumJerk
        assert self.mission is not None
        capture_t = elapsed_s - self.capture_delay_s
        p0, v0, a0, _, _ = self.mission.execution_sample(capture_t, lift_allowed=False)
        # Blend lightly toward measured position/velocity if close, avoiding huge attitude snaps
        if pos_now is not None and np.linalg.norm(np.asarray(pos_now) - p0) < 0.25:
            p0 = np.asarray(pos_now, dtype=float)
            v0 = np.asarray(vel_now, dtype=float)
            a0 = np.zeros(3, dtype=float)

        bridge_duration = self.LIFT_BRIDGE_DURATION_S
        join_t = min(self.mission.end_time, max(self.mission.firm_time, capture_t) + bridge_duration)
        p1, v1, a1, _, _ = self.mission.execution_sample(join_t, lift_allowed=True)
        if join_t <= self.mission.firm_time + 1e-3 or np.linalg.norm(p1 - p0) < 1e-4:
            self.lift_bridge = None
            self.time_shift_s = self.mission.firm_time - elapsed_s
            return
        self.lift_bridge = MinimumJerk(
            np.vstack((p0, p1)),
            [bridge_duration],
            start_velocity=v0,
            start_acceleration=a0,
            end_velocity=v1,
            end_acceleration=a1,
        )
        self.lift_bridge_start_elapsed = float(elapsed_s)
        self.lift_bridge_join_mission_t = float(join_t)
        self.time_shift_s = float(join_t - (elapsed_s + bridge_duration))

    def _mocap_pickup_preview_end(self):
        assert self.mission is not None
        return self.mission.firm_time + self.capture_delay_s + max(.22, self.cfg.mocap_close_hold_s + .10)

    def _build_mocap_lift_z_bridge(self, elapsed_s: float):
        from .minco import MinimumJerk
        assert self.mission is not None
        duration = self.LIFT_BRIDGE_DURATION_S
        join_t = elapsed_s - self.capture_delay_s + duration
        firm_position = self.mission.sample(self.mission.firm_time)[0]
        p1, v1, a1, _, _ = self.mission.sample(join_t)
        self.mocap_lift_z_bridge = MinimumJerk(
            [[firm_position[2]], [p1[2]]], [duration],
            end_velocity=v1[2:], end_acceleration=a1[2:],
        )

    def _sample_active_reference(self, query_elapsed_s: float, *, lift_allowed: bool,
                                 preview_lift: bool, lift_hold_t: float | None):
        if self.exec_phase == 'failed' or self.mission is None:
            hold_p = np.zeros(3, dtype=float) if self.fail_hold_pos is None else self.fail_hold_pos
            return hold_p.copy(), np.zeros(3, dtype=float), np.zeros(3, dtype=float), float(self.fail_hold_yaw), 0.0
        if self.mocap_confirm_hold_pos is not None:
            return self.mocap_confirm_hold_pos.copy(), np.zeros(3), np.zeros(3), self.mission.yaw, 0.0

        t_q = max(0.0, float(query_elapsed_s)) if lift_hold_t is None else lift_hold_t
        if lift_allowed and self.lift_bridge is not None and lift_hold_t is None:
            bridge_dt = float(self.lift_bridge.knots[-1])
            local_bt = t_q - self.lift_bridge_start_elapsed
            if 0.0 <= local_bt < bridge_dt:
                bp, bv, ba = self.lift_bridge(local_bt)
                return np.asarray(bp, dtype=float), np.asarray(bv, dtype=float), np.asarray(ba, dtype=float), float(self.mission.yaw), 0.0

        mission_t = float(np.clip(t_q + (self.time_shift_s if lift_allowed else -self.capture_delay_s),
                                  0.0, self.mission.end_time))
        p, v, a, yaw, yd = self.mission.execution_sample(mission_t, lift_allowed=lift_allowed or preview_lift)
        if preview_lift and mission_t >= self.mission.firm_time:
            firm_z = self.mission.sample(self.mission.firm_time)[0][2]
            p, v, a = np.r_[p[:2], firm_z], np.r_[v[:2], 0.], np.r_[a[:2], 0.]
        elif lift_allowed and self.mocap_lift_z_bridge is not None:
            local_t = t_q - self.mocap_lift_started_s
            if 0. <= local_t < self.mocap_lift_z_bridge.knots[-1]:
                z, vz, az = self.mocap_lift_z_bridge(local_t)
                p, v, a = np.r_[p[:2], z], np.r_[v[:2], vz], np.r_[a[:2], az]
        if lift_hold_t is not None:
            return np.asarray(p, dtype=float), np.zeros(3), np.zeros(3), float(yaw), 0.0
        return np.asarray(p, dtype=float), np.asarray(v, dtype=float), np.asarray(a, dtype=float), float(yaw), float(yd)

    def sample_horizon(self, elapsed_s: float, *, lift_allowed: bool,
                       n_points: int = HORIZON_POINTS, dt: float = HORIZON_DT) -> np.ndarray:
        """Sample synchronized 9-point NMPC reference horizon `[x,y,z,vx,vy,vz,ax,ay,az,yaw,yaw_dot]`."""
        start = float(elapsed_s)
        # Gate preview by the elapsed time, so future rows continue across
        # firm contact while the mocap confirmation window is still open.
        preview_lift = (
            self.mission is not None and self.cfg.grasp_confirm_mode == 'mocap_carry'
            and self.exec_phase in ('approach', 'closing', 'contact_confirm')
            and start <= self._mocap_pickup_preview_end()
        )
        lift_hold_t = None
        if lift_allowed and self.mocap_lift_started_s is not None and not self.confirmed_latch:
            preview_end = self.mocap_lift_started_s + self.LIFT_BRIDGE_DURATION_S
            # Hold only once the aircraft actually reaches the lift limit.
            if start >= preview_end:
                lift_hold_t = preview_end
        if self.mission is not None and self.exec_phase == 'approach' and not lift_allowed:
            # Keep the planned contact-speed segment ahead of a late aircraft.
            # Advance each horizon row from the same anchor through the certified pickup path.
            start = min(start, self.mission.grasp_time)
        rows = []
        for k in range(int(n_points)):
            p, v, a, yaw, yd = self._sample_active_reference(
                start + k * float(dt), lift_allowed=lift_allowed,
                preview_lift=preview_lift, lift_hold_t=lift_hold_t,
            )
            rows.append(np.r_[p, v, a, yaw, yd])
        arr = np.asarray(rows, dtype=float)
        if arr.shape != (int(n_points), 11) or not np.all(np.isfinite(arr)):
            raise RuntimeError('Generated non-finite NMPC reference horizon')
        return arr

    def step_closed_loop(
        self,
        *,
        elapsed_s: float,
        pos_world,
        vel_world,
        quat_xyzw,
        gyro_body=(0.0, 0.0, 0.0),
        target_vel_world=(0.0, 0.0, 0.0),
        box_pos_world=None,
        measured_delta_m: float | None = None,
        measured_delta_dot_m_s: float = 0.0,
        grasp_confirmed: bool = False,
        actuator_empty_limit: bool = False,
        actuator_load_lost: bool = False,
        actuator_fault: bool = False,
    ):
        """Closed-loop dynamic grasp supervisor + synchronized 9-point horizon & actuator command."""
        if self.mission is None and self.exec_phase != 'failed':
            raise RuntimeError('No active GraspMission planned')

        pos_w = np.asarray(pos_world, dtype=float)
        vel_w = np.asarray(vel_world, dtype=float)
        rot_wb = quaternion_to_rotation_matrix(*quat_xyzw)
        yaw_now = float(np.arctan2(rot_wb[1, 0], rot_wb[0, 0]))
        t = max(0.0, float(elapsed_s))
        mocap_carry = self.cfg.grasp_confirm_mode == 'mocap_carry'
        box = None
        if mocap_carry and box_pos_world is not None:
            sample = np.asarray(box_pos_world, dtype=float)
            if sample.shape == (3,) and np.isfinite(sample).all():
                box = sample
        if mocap_carry and self.exec_phase == 'approach' and self.box_z0 is None and box is not None:
            self.box_z0 = float(box[2])
        empty_delta = self.actuator.config.empty_close_delta_m
        empty_limit = actuator_empty_limit or (
            mocap_carry and measured_delta_m is not None and empty_delta is not None
            and measured_delta_m >= empty_delta
        )

        if actuator_fault and self.exec_phase != 'failed':
            self._fail('actuator_fault', pos_w, yaw_now)

        closure_lead_s = 0.0
        if self.mission is not None and self.exec_phase != 'failed':
            delta_now = float(0.0 if measured_delta_m is None else measured_delta_m)
            in_window, _, local_rel_vel = check_dynamic_grasp_window(
                self.mission,
                pos_w,
                vel_w,
                rot_wb,
                delta_now,
                self.actuator.kinematics,
                contact_speed_m_s=self.cfg.grasp_speed_m_s,
                target_vel_world=target_vel_world,
                body_gyro_rad_s=gyro_body,
                delta_dot_m_s=measured_delta_dot_m_s,
            )
            capture = CaptureDynamics(
                self.cfg.payload_mass_kg,
                self.cfg.grasp_speed_m_s,
                self.cfg.grip_friction,
                self.cfg.grip_stiffness,
            )
            axial_speed = float(local_rel_vel[0])
            closure_lead_s = float(capture.lead(max(0.0, axial_speed), self.cfg.grasp_speed_m_s))
            lead_speed = max(self.cfg.grasp_speed_m_s, axial_speed)
            # Keep the time gate aligned with the expanded spatial window at high speed.
            extra_entry_s = min(0.08, _extra_grasp_entry_distance_m(lead_speed) / max(lead_speed, 0.55))
            time_gate = t >= (self.mission.grasp_time - 0.22 - extra_entry_s - closure_lead_s)

            if self.exec_phase == 'approach':
                if t > self.mission.grasp_time + self.cfg.miss_window_timeout_s:
                    self._fail('missed_grasp_window', pos_w, yaw_now)
                elif time_gate and in_window and (not mocap_carry or box is not None):
                    # Start a late pass at the contact knot without extending wall-clock deadlines.
                    self.capture_delay_s = max(0.0, t - self.mission.grasp_time)
                    self.exec_phase = 'closing'

            if self.exec_phase in ('closing', 'contact_confirm'):
                firm_reached = t - self.capture_delay_s >= self.mission.firm_time
                if firm_reached:
                    self.exec_phase = 'contact_confirm'

                effective_confirmed = bool(grasp_confirmed) or (
                    not self.cfg.require_grasp_confirmation and firm_reached
                )
                if mocap_carry:
                    firm_delta, _ = self.mission.sample_winch(self.mission.firm_time)
                    min_clamp = self.cfg.mocap_min_clamp_delta_m
                    fast_close = self.actuator.config.fast_close_delta_m
                    if min_clamp is None and fast_close is not None:
                        min_clamp = fast_close - .003
                    threshold = max(firm_delta - self.cfg.mocap_firm_delta_tolerance_m, min_clamp or 0.)
                    near_firm_delta = (measured_delta_m is not None
                                       and measured_delta_m >= threshold)
                    if not near_firm_delta:
                        self.mocap_clamp_since_s = None
                    elif self.mocap_clamp_since_s is None:
                        self.mocap_clamp_since_s = t
                    effective_confirmed = (firm_reached and box is not None and self.mocap_clamp_since_s is not None
                                           and t - self.mocap_clamp_since_s >= self.cfg.mocap_close_hold_s)
                if empty_limit:
                    self._fail('empty_stroke_limit_missed_object', pos_w, yaw_now)
                elif t > self.mission.firm_time + self.cfg.closure_timeout_s:
                    self._fail('grasp_confirmation_timeout', pos_w, yaw_now)
                elif mocap_carry and (self.mocap_confirm_hold_pos is not None or t > self._mocap_pickup_preview_end()):
                    if self.mocap_confirm_hold_pos is None:
                        self.mocap_confirm_hold_pos = pos_w.copy()
                elif effective_confirmed:
                    if mocap_carry:
                        self.mocap_lift_started_s = t
                        # Keep the same trajectory clock used in the preview.
                        self.time_shift_s = -self.capture_delay_s
                        self._build_mocap_lift_z_bridge(t)
                    else:
                        self.confirmed_latch = True
                        self._build_lift_bridge(t, pos_w, vel_w)
                    self.exec_phase = 'lift'

            elif self.exec_phase in ('lift', 'transfer', 'delivery_hold'):
                if mocap_carry and empty_limit:
                    self.confirmed_latch = False
                    self.mocap_lift_started_s = None
                    self._fail('empty_stroke_limit_missed_object', pos_w, yaw_now)
                elif (self._mocap_carry_lost(t, box, pos_w) if mocap_carry
                      else self.cfg.require_grasp_confirmation and actuator_load_lost):
                    self.confirmed_latch = False
                    self._fail('load_lost_in_flight', pos_w, yaw_now)
                elif not mocap_carry or self.confirmed_latch:
                    mission_t = t + self.time_shift_s
                    if mission_t >= self.mission.end_time:
                        self.exec_phase = 'delivery_hold'
                    elif mission_t >= self.mission.transfer_time:
                        self.exec_phase = 'transfer'
                    else:
                        self.exec_phase = 'lift'

        lift_allowed = self.exec_phase in ('lift', 'transfer', 'delivery_hold')
        horizon = self.sample_horizon(t, lift_allowed=lift_allowed)
        row0 = horizon[0]

        if self.exec_phase == 'failed' or self.mission is None:
            act_cmd = self.actuator.stop_command(measured_delta_m, hold_load=self.hold_load)
            finished = False
        else:
            clamping = self.exec_phase in ('closing', 'contact_confirm', 'lift', 'transfer', 'delivery_hold')
            mission_t = float(np.clip(t + (self.time_shift_s if lift_allowed else 0.0), 0.0, self.mission.end_time))
            act_cmd = self.actuator.compute_command(
                self.mission,
                mission_t,
                measured_delta_m,
                clamping=clamping,
                loaded=self.hold_load,
                extra_lead_s=closure_lead_s,
            )
            finished = (self.exec_phase == 'delivery_hold')

        cmd = {
            'position': row0[:3].copy(),
            'velocity': row0[3:6].copy(),
            'acceleration': row0[6:9].copy(),
            'yaw': float(row0[9]),
            'yaw_dot': float(row0[10]),
            'phase': self.exec_phase,
            'fail_reason': self.fail_reason,
            'loaded': bool(self.confirmed_latch),
            'finished': bool(finished),
        }
        return cmd, horizon, act_cmd


@dataclass(frozen=True)
class ResidualBridgeConfig:
    checkpoint_path: str
    control_dt_s: float = 0.02
    hover_thrust: float = 0.47
    gravity: float = 9.8015
    min_throttle: float = 0.05
    max_throttle: float = 0.90
    rate_limit_rad_s: tuple = (-3.14, 3.14)
    obs_timeout_s: float = 0.15
    enabled: bool = False


class ResidualBridgeRuntime:
    """Safety-gated 4-channel CTBR PPO residual wrapper over ROS 1 NMPC output.

    When `cfg.enabled` is `False`, TorchScript loading is skipped entirely so
    pure-NMPC flight has zero dependency on `torch`.
    """

    def __init__(self, cfg: ResidualBridgeConfig):
        self.cfg = cfg
        self.thr_to_acc = float(cfg.gravity) / float(cfg.hover_thrust)
        self.predict = (
            load_policy(Path(cfg.checkpoint_path), float(cfg.control_dt_s))
            if cfg.enabled else None
        )
        self.previous_baseline = np.array([float(cfg.gravity), 0.0, 0.0, 0.0], dtype=float)
        self.previous_residual = np.zeros(4, dtype=float)
        self.previous_velocity = None
        self.previous_vel_time = None
        self.world_acc = np.zeros(3, dtype=float)

    def reset(self):
        if self.predict is not None:
            self.predict.reset()
        self.previous_baseline = np.array([float(self.cfg.gravity), 0.0, 0.0, 0.0], dtype=float)
        self.previous_residual = np.zeros(4, dtype=float)
        self.previous_velocity = None
        self.previous_vel_time = None
        self.world_acc = np.zeros(3, dtype=float)

    def update_velocity_estimate(self, vel, stamp_s: float):
        v = np.asarray(vel, dtype=float)
        if self.previous_velocity is not None and self.previous_vel_time is not None:
            dt = stamp_s - self.previous_vel_time
            if 1e-4 < dt < 0.25 and np.all(np.isfinite(v)):
                raw_acc = (v - self.previous_velocity) / dt
                self.world_acc = 0.5 * self.world_acc + 0.5 * raw_acc
        self.previous_velocity = v.copy()
        self.previous_vel_time = float(stamp_s)

    def step(self, *, baseline_throttle: float, baseline_rates, pos, vel, quat_xyzw, gyro,
             reference, loaded: bool, armed: bool, offboard: bool, fsm_cmd: int,
             obs_age_s: float):
        base_throttle = float(baseline_throttle)
        base_rates = np.asarray(baseline_rates, dtype=float)
        gate_ok = (
            self.cfg.enabled
            and self.predict is not None
            and armed
            and offboard
            and int(fsm_cmd) in (5, 6)
            and float(obs_age_s) <= self.cfg.obs_timeout_s
            and np.isfinite(base_throttle)
            and np.all(np.isfinite(base_rates))
        )
        if not gate_ok:
            if self.predict is not None:
                self.predict.reset()
            self.previous_baseline = np.array([float(self.cfg.gravity), 0.0, 0.0, 0.0], dtype=float)
            self.previous_residual = np.zeros(4, dtype=float)
            return base_throttle, base_rates, False

        try:
            rot = quaternion_to_rotation_matrix(*quat_xyzw)
            baseline_acc = base_throttle * self.thr_to_acc
            # Match simulation JointNode (`joint_node.py:559-564`): pass previous tick's
            # uncompensated baseline into `observation()`, then record current baseline.
            feat26 = observation(
                np.asarray(pos, dtype=float),
                np.asarray(vel, dtype=float),
                rot,
                np.asarray(gyro, dtype=float),
                reference,
                self.previous_baseline,
                self.previous_residual,
                self.world_acc,
                bool(loaded),
            )
            if feat26.shape != (OBS_SIZE,) or not np.all(np.isfinite(feat26)):
                raise ValueError('Nonfinite CTBR observation')
            action = np.clip(np.asarray(self.predict(feat26), dtype=float), -1.0, 1.0)
            self.previous_baseline = np.r_[baseline_acc, base_rates]
            thrust_corr = float(np.clip(
                self.previous_residual[0] + INCREMENT_LIMIT * action[0],
                -THRUST_LIMIT, THRUST_LIMIT,
            ))
            target_acc = baseline_acc + thrust_corr
            throttle = float(np.clip(target_acc / self.thr_to_acc,
                                     self.cfg.min_throttle, self.cfg.max_throttle))
            applied_thrust = throttle * self.thr_to_acc - baseline_acc
            rates_cmd = np.clip(
                base_rates + RATE_LIMIT * action[1:],
                self.cfg.rate_limit_rad_s[0], self.cfg.rate_limit_rad_s[1],
            )
            self.previous_residual = np.r_[applied_thrust, rates_cmd - base_rates]
            return throttle, rates_cmd, True
        except (ValueError, RuntimeError):
            self.predict.reset()
            self.previous_baseline = np.array([float(self.cfg.gravity), 0.0, 0.0, 0.0], dtype=float)
            self.previous_residual = np.zeros(4, dtype=float)
            return base_throttle, base_rates, False


def _wrap_angle(angle: float) -> float:
    return float(np.arctan2(np.sin(angle), np.cos(angle)))


@dataclass(frozen=True)
class MocapTargetConfig:
    mocap_to_odom_xyz: tuple = (0.0, 0.0, 0.0)
    mocap_to_odom_yaw_rad: float = 0.0
    marker_to_box_offset_body_m: tuple = (0.0, 0.0, 0.0)
    ema_alpha: float = 0.35
    vel_ema_alpha: float = 0.25
    max_jump_m: float = 0.30
    reacquire_after_rejects: int = 5
    timeout_s: float = 0.25
    reject_repeated_pose: bool = False


class MocapTargetTracker:
    """Transforms and filters mocap target poses and velocities into the world/odom frame."""

    def __init__(self, cfg: MocapTargetConfig | None = None):
        self.cfg = MocapTargetConfig() if cfg is None else cfg
        self.t_xyz = np.asarray(self.cfg.mocap_to_odom_xyz, dtype=float)
        self.t_yaw = float(self.cfg.mocap_to_odom_yaw_rad)
        self.filtered_pos: np.ndarray | None = None
        self.filtered_yaw: float | None = None
        self.filtered_vel = np.zeros(3, dtype=float)
        self.last_stamp_s: float | None = None
        self._last_input_stamp_s: float | None = None
        self._last_raw_pose: tuple | None = None
        self._consecutive_rejects = 0

    def align_from_vehicle_poses(self, vehicle_odom_pos, vehicle_odom_yaw: float,
                                 vehicle_mocap_pos, vehicle_mocap_yaw: float):
        """Calibrate static mocap->odom alignment from paired vehicle poses."""
        dyaw = _wrap_angle(float(vehicle_odom_yaw) - float(vehicle_mocap_yaw))
        c, s = np.cos(dyaw), np.sin(dyaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        self.t_yaw = dyaw
        self.t_xyz = np.asarray(vehicle_odom_pos, dtype=float) - rot @ np.asarray(vehicle_mocap_pos, dtype=float)
        self.filtered_pos = None
        self.filtered_yaw = None
        self.filtered_vel = np.zeros(3, dtype=float)
        self.last_stamp_s = None
        self._last_input_stamp_s = None
        self._last_raw_pose = None
        self._consecutive_rejects = 0
        return self.t_xyz.copy(), self.t_yaw

    def align_from_pose_batches(self, odom_positions, odom_yaws, mocap_positions, mocap_yaws):
        """Multi-sample circular-mean yaw + translation alignment to suppress single-frame jitter."""
        o_pos = np.mean(np.asarray(odom_positions, dtype=float), axis=0)
        m_pos = np.mean(np.asarray(mocap_positions, dtype=float), axis=0)
        dyaws = np.asarray(odom_yaws, dtype=float) - np.asarray(mocap_yaws, dtype=float)
        mean_dyaw = float(np.arctan2(np.mean(np.sin(dyaws)), np.mean(np.cos(dyaws))))
        c, s = np.cos(mean_dyaw), np.sin(mean_dyaw)
        rot = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        self.t_yaw = mean_dyaw
        self.t_xyz = o_pos - rot @ m_pos
        self.filtered_pos = None
        self.filtered_yaw = None
        self.filtered_vel = np.zeros(3, dtype=float)
        self.last_stamp_s = None
        self._last_input_stamp_s = None
        self._last_raw_pose = None
        self._consecutive_rejects = 0
        return self.t_xyz.copy(), self.t_yaw

    def update(self, mocap_pos, mocap_quat_xyzw, stamp_s: float):
        pos_m = np.asarray(mocap_pos, dtype=float)
        if not np.all(np.isfinite(pos_m)) or not np.isfinite(stamp_s):
            raise ValueError('Nonfinite mocap position or timestamp')
        if self._last_input_stamp_s is not None and stamp_s <= self._last_input_stamp_s:
            return self.filtered_pos.copy(), float(self.filtered_yaw), False

        rot_m = quaternion_to_rotation_matrix(*mocap_quat_xyzw)
        self._last_input_stamp_s = float(stamp_s)
        raw_pose = (*pos_m, *mocap_quat_xyzw)
        if self.cfg.reject_repeated_pose and raw_pose == self._last_raw_pose:
            # A new timestamp on an identical raw pose must not refresh the carry sample.
            self._consecutive_rejects = 0
            return self.filtered_pos.copy(), float(self.filtered_yaw), False
        box_m = pos_m + rot_m @ np.asarray(self.cfg.marker_to_box_offset_body_m, dtype=float)
        yaw_m = float(np.arctan2(rot_m[1, 0], rot_m[0, 0]))

        c, s = np.cos(self.t_yaw), np.sin(self.t_yaw)
        rot_align = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=float)
        pos_odom = rot_align @ box_m + self.t_xyz
        yaw_odom = _wrap_angle(yaw_m + self.t_yaw)

        if self.filtered_pos is not None and np.linalg.norm(pos_odom - self.filtered_pos) > self.cfg.max_jump_m:
            self._consecutive_rejects += 1
            if (self.cfg.reacquire_after_rejects <= 0
                    or self._consecutive_rejects < self.cfg.reacquire_after_rejects):
                return self.filtered_pos.copy(), float(self.filtered_yaw), False
            self.filtered_pos = None

        if self.filtered_pos is None or not self.is_fresh(stamp_s):
            # Start the filter at the recovered pose so pre-gap coordinates cannot bias it.
            self.filtered_pos = pos_odom
            self.filtered_yaw = yaw_odom
            self.filtered_vel = np.zeros(3, dtype=float)
        else:
            prev_pos = self.filtered_pos.copy()
            a = float(np.clip(self.cfg.ema_alpha, 0.05, 1.0))
            self.filtered_pos = (1.0 - a) * self.filtered_pos + a * pos_odom
            self.filtered_yaw = _wrap_angle(float(self.filtered_yaw) + a * _wrap_angle(yaw_odom - float(self.filtered_yaw)))
            if self.last_stamp_s is not None:
                dt = float(stamp_s) - self.last_stamp_s
                if 1e-4 < dt < 0.25:
                    raw_vel = np.clip((self.filtered_pos - prev_pos) / dt, -3.0, 3.0)
                    av = float(np.clip(self.cfg.vel_ema_alpha, 0.05, 1.0))
                    self.filtered_vel = (1.0 - av) * self.filtered_vel + av * raw_vel

        self._consecutive_rejects = 0
        self._last_raw_pose = raw_pose
        self.last_stamp_s = float(stamp_s)
        return self.filtered_pos.copy(), float(self.filtered_yaw), True

    def is_fresh(self, now_s: float) -> bool:
        return self.last_stamp_s is not None and abs(float(now_s) - self.last_stamp_s) <= self.cfg.timeout_s
