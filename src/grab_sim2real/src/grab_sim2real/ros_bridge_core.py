"""Pure-Python runtime logic for the ROS 1 Noetic sim2real nodes.

Keeping planning, sampling, and CTBR residual gating decoupled from `rospy`
allows full unit & integration testing in any Python environment.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .actuator_interface import ActuatorCommand, ActuatorConfig, ActuatorInterface
from .ctbr_residual import OBS_SIZE, RATE_LIMIT, load_policy, observation
from .grasp_mission import GraspMission, plan_grasp_delivery
from .thrust_residual import INCREMENT_LIMIT, THRUST_LIMIT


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


class PlannerRuntime:
    """Generates and samples obstacle-free 5D MINCO grasp-and-deliver plans."""

    def __init__(self, planner_cfg: PlannerConfig | None = None,
                 actuator_cfg: ActuatorConfig | None = None):
        self.cfg = PlannerConfig() if planner_cfg is None else planner_cfg
        self.actuator = ActuatorInterface(actuator_cfg)
        self.mission: GraspMission | None = None

    def plan(self, start_pos, start_vel, box_center, box_yaw: float,
             delivery_goal, *, initial_yaw: float | None = None,
             obstacles=()) -> GraspMission:
        obs_arr = np.asarray(obstacles, dtype=float)
        if obs_arr.size == 0:
            obs_arr = np.zeros((0, 2, 3), dtype=float)
        self.mission = plan_grasp_delivery(
            np.asarray(start_pos, dtype=float),
            np.asarray(start_vel, dtype=float),
            np.asarray(box_center, dtype=float),
            float(box_yaw),
            np.asarray(delivery_goal, dtype=float),
            obstacles=obs_arr,
            table_height=self.cfg.table_height_m,
            box_half_size=tuple(self.cfg.box_half_size_m),
            preload_force=self.cfg.preload_force_n,
            transfer_speed_limit=self.cfg.transfer_speed_limit_m_s,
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
            kinematics=self.actuator.kinematics,
            entry_gap_margin=self.actuator.config.entry_gap_margin_m,
            grip_compression=self.actuator.config.grip_compression_m,
            yaw_rate_limit=self.cfg.yaw_rate_limit_rad_s,
        )
        return self.mission

    def sample_step(self, elapsed_s: float, measured_delta_m: float | None = None,
                    *, loaded_override: bool | None = None):
        if self.mission is None:
            raise RuntimeError('No active GraspMission planned')
        t = float(np.clip(elapsed_s, 0.0, self.mission.end_time))
        pos, vel, acc, yaw, yaw_rate = self.mission.execution_sample(t, lift_allowed=True)
        loaded = (t >= self.mission.firm_time) if loaded_override is None else bool(loaded_override)
        actuator_cmd: ActuatorCommand = self.actuator.compute_command(
            self.mission, t, measured_delta_m, loaded=loaded,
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


@dataclass(frozen=True)
class ResidualBridgeConfig:
    checkpoint_path: str
    control_dt_s: float = 0.02
    hover_thrust: float = 0.47
    gravity: float = 9.8015
    min_throttle: float = 0.05
    max_throttle: float = 0.90
    rate_limit_rad_s: tuple = (-6.0, 6.0)
    obs_timeout_s: float = 0.15
    enabled: bool = False


class ResidualBridgeRuntime:
    """Safety-gated 4-channel CTBR PPO residual wrapper over ROS 1 NMPC output."""

    def __init__(self, cfg: ResidualBridgeConfig):
        self.cfg = cfg
        self.thr_to_acc = float(cfg.gravity) / float(cfg.hover_thrust)
        self.predict = load_policy(Path(cfg.checkpoint_path), float(cfg.control_dt_s))
        self.previous_residual = np.zeros(4, dtype=float)
        self.previous_velocity = None
        self.previous_vel_time = None
        self.world_acc = np.zeros(3, dtype=float)

    def reset(self):
        self.predict.reset()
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
                self.world_acc = 0.6 * self.world_acc + 0.4 * raw_acc
        self.previous_velocity = v.copy()
        self.previous_vel_time = float(stamp_s)

    def step(self, *, baseline_throttle: float, baseline_rates, pos, vel, quat_xyzw, gyro,
             reference, loaded: bool, armed: bool, offboard: bool, fsm_cmd: int,
             obs_age_s: float):
        base_throttle = float(baseline_throttle)
        base_rates = np.asarray(baseline_rates, dtype=float)
        gate_ok = (
            self.cfg.enabled
            and armed
            and offboard
            and int(fsm_cmd) in (5, 6)
            and float(obs_age_s) <= self.cfg.obs_timeout_s
            and np.isfinite(base_throttle)
            and np.all(np.isfinite(base_rates))
        )
        if not gate_ok:
            self.predict.reset()
            self.previous_residual = np.zeros(4, dtype=float)
            return base_throttle, base_rates, False

        try:
            rot = quaternion_to_rotation_matrix(*quat_xyzw)
            baseline_acc = base_throttle * self.thr_to_acc
            baseline_vec = np.r_[baseline_acc, base_rates]
            feat26 = observation(
                np.asarray(pos, dtype=float),
                np.asarray(vel, dtype=float),
                rot,
                np.asarray(gyro, dtype=float),
                reference,
                baseline_vec,
                self.previous_residual,
                self.world_acc,
                bool(loaded),
            )
            if feat26.shape != (OBS_SIZE,) or not np.all(np.isfinite(feat26)):
                raise ValueError('Nonfinite CTBR observation')
            action = np.clip(np.asarray(self.predict(feat26), dtype=float), -1.0, 1.0)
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
            self.previous_residual = np.zeros(4, dtype=float)
            return base_throttle, base_rates, False
