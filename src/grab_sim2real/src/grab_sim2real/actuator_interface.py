"""Configurable actuator/winch interface for real-vehicle deployment.

Enforces explicit motor-stroke calibration before flight (unless dry-run is
explicitly authorized) and prevents premature jaw closure prior to entering
the spatial + relative-velocity grasp window.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .winch_kinematics import WinchKinematics, default_kinematics


@dataclass(frozen=True)
class ActuatorConfig:
    calibrated: bool = False
    allow_uncalibrated_dry_run: bool = False
    delta_max_m: float | None = None
    empty_close_delta_m: float | None = None
    v_max_m_s: float | None = None
    spool_radius_m: float | None = None
    origin_offset_body_m: tuple = (0.0, 0.0, 0.0)
    command_mode: str = 'velocity'  # 'velocity' or 'position'
    preclosure_lead_s: float = 0.08
    entry_gap_margin_m: float = 0.020
    grip_compression_m: float = 0.008
    fast_close_delta_m: float | None = None

    def is_flight_calibrated(self) -> bool:
        return (
            bool(self.calibrated)
            and self.delta_max_m is not None and float(self.delta_max_m) > 1e-3
            and self.v_max_m_s is not None and float(self.v_max_m_s) > 1e-3
            and (self.spool_radius_m is None or float(self.spool_radius_m) > 1e-4)
        )

    def validate_ready_for_flight(self):
        if self.is_flight_calibrated() or bool(self.allow_uncalibrated_dry_run):
            return
        missing = []
        if not self.calibrated:
            missing.append('actuator.calibrated=true')
        if self.delta_max_m is None:
            missing.append('actuator.delta_max_m')
        if self.v_max_m_s is None:
            missing.append('actuator.v_max_m_s')
        if self.spool_radius_m is None:
            missing.append('actuator.spool_radius_m')
        if self.empty_close_delta_m is None:
            missing.append('actuator.empty_close_delta_m')
        raise RuntimeError(
            'Actuator stroke is NOT calibrated; refusing real-flight mission! '
            f'Complete bench calibration and set: {", ".join(missing)} '
            '(or set actuator.allow_uncalibrated_dry_run=true ONLY for bench dry-run without motor).'
        )

    def resolve_kinematics(self) -> WinchKinematics:
        base = default_kinematics()
        return base.with_overrides(
            delta_max_m=self.delta_max_m,
            v_max_m_s=self.v_max_m_s,
            origin_offset_body_m=self.origin_offset_body_m,
        )


@dataclass(frozen=True)
class ActuatorCommand:
    delta_target_m: float
    delta_dot_m_s: float
    gap_target_m: float
    clamping: bool
    loaded: bool
    mode: str
    phase_cmd: str = 'OPEN'  # 'OPEN', 'CLOSE', 'HOLD', or 'STOP'


class ActuatorInterface:
    """Computes real-time gripper/winch setpoints from a planned `GraspMission`."""

    def __init__(self, config: ActuatorConfig | None = None):
        self.config = ActuatorConfig() if config is None else config
        self.kinematics = self.config.resolve_kinematics()
        fast_close = self.config.fast_close_delta_m
        if fast_close is not None:
            empty_close = self.config.empty_close_delta_m
            close_limit = self.kinematics.delta_max if empty_close is None else min(
                self.kinematics.delta_max, empty_close,
            )
            if not 0. < fast_close < close_limit:
                raise ValueError('fast_close_delta_m must be below the calibrated closing limit')

    def stop_command(self, measured_delta_m: float | None = None, *, hold_load: bool = False) -> ActuatorCommand:
        delta = float(0.0 if measured_delta_m is None else np.clip(measured_delta_m, 0.0, self.kinematics.delta_max))
        return ActuatorCommand(
            delta_target_m=delta,
            delta_dot_m_s=0.0,
            gap_target_m=float(self.kinematics.gap_width(delta)),
            clamping=bool(hold_load),
            loaded=bool(hold_load),
            mode=self.config.command_mode,
            phase_cmd='HOLD' if hold_load else 'STOP',
        )

    def compute_command(self, mission, elapsed_s: float, measured_delta_m: float | None = None,
                        *, clamping: bool | None = None, loaded: bool = False,
                        extra_lead_s: float = 0.0) -> ActuatorCommand:
        t = max(0.0, float(elapsed_s))
        # Crucial fix: never authorize clamping at `mission.offset` (start of pickup approach)!
        # Clamping is authorized either explicitly by the spatial+velocity grasp window,
        # or (in offline dry-run) within `preclosure_lead_s` of `mission.grasp_time`.
        if clamping is None:
            is_clamping = bool(loaded) or (t >= float(mission.grasp_time) - self.config.preclosure_lead_s)
        else:
            is_clamping = bool(clamping) or bool(loaded)

        lead_s = (self.config.preclosure_lead_s + max(0.0, float(extra_lead_s))) if (is_clamping and not loaded) else 0.0
        query_t = t + lead_s
        from .joint_optimizer import joint_winch_velocity, winch_reference
        ref_delta, ref_rate = winch_reference(mission, query_t, clamping=is_clamping, loaded=loaded)
        current_delta = float(ref_delta if measured_delta_m is None else measured_delta_m)
        vel_cmd = joint_winch_velocity(
            mission, query_t, current_delta, self.kinematics.v_max,
            clamping=is_clamping, loaded=loaded,
        )
        if self.config.command_mode == 'position':
            vel_cmd = float(np.clip(ref_rate, -self.kinematics.v_max, self.kinematics.v_max))
            if is_clamping:
                vel_cmd = max(vel_cmd, 0.0)

        delta_target = float(np.clip(ref_delta, 0.0, self.kinematics.delta_max))
        fast_close = self.config.fast_close_delta_m
        if is_clamping and not loaded and fast_close is not None:
            delta_target = max(delta_target, fast_close)
            if current_delta < fast_close - .002:
                vel_cmd = self.kinematics.v_max
        if loaded and measured_delta_m is not None:
            # Never command opening while carrying payload
            delta_target = max(delta_target, float(np.clip(measured_delta_m, 0.0, self.kinematics.delta_max)))

        if loaded:
            phase_cmd = 'HOLD'
        elif is_clamping:
            phase_cmd = 'CLOSE'
        else:
            phase_cmd = 'OPEN'

        gap_target = float(self.kinematics.gap_width(delta_target))
        return ActuatorCommand(
            delta_target_m=delta_target,
            delta_dot_m_s=float(vel_cmd),
            gap_target_m=gap_target,
            clamping=is_clamping,
            loaded=bool(loaded),
            mode=self.config.command_mode,
            phase_cmd=phase_cmd,
        )
