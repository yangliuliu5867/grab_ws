"""Configurable actuator/winch interface for real-vehicle deployment.

Once the real motor stroke, closing speed/delay, and control strategy are
finalized, plug the hardware driver or topic mapping into `ActuatorConfig`
and `ActuatorInterface`.
"""
from dataclasses import dataclass
import numpy as np

from .joint_optimizer import joint_winch_velocity
from .winch_kinematics import WinchKinematics, default_kinematics


@dataclass(frozen=True)
class ActuatorConfig:
    delta_max_m: float | None = None
    v_max_m_s: float | None = None
    command_mode: str = 'velocity'  # 'velocity' or 'position'
    preclosure_lead_s: float = 0.08
    entry_gap_margin_m: float = 0.020
    grip_compression_m: float = 0.008

    def resolve_kinematics(self) -> WinchKinematics:
        base = default_kinematics()
        if self.delta_max_m is None and self.v_max_m_s is None:
            return base
        return WinchKinematics({
            'delta_max_m': float(base.delta_max if self.delta_max_m is None else self.delta_max_m),
            'v_max_m_s': float(base.v_max if self.v_max_m_s is None else self.v_max_m_s),
            'coefficients': base.coefficients.tolist(),
        })


@dataclass(frozen=True)
class ActuatorCommand:
    delta_target_m: float
    delta_dot_m_s: float
    gap_target_m: float
    clamping: bool
    loaded: bool
    mode: str


class ActuatorInterface:
    """Computes real-time gripper/winch setpoints from a planned `GraspMission`."""

    def __init__(self, config: ActuatorConfig | None = None):
        self.config = ActuatorConfig() if config is None else config
        self.kinematics = self.config.resolve_kinematics()

    def compute_command(self, mission, elapsed_s: float, measured_delta_m: float | None = None,
                        *, loaded: bool = False) -> ActuatorCommand:
        t = max(0.0, float(elapsed_s))
        clamping = t >= float(mission.offset)
        ref_delta, ref_rate = mission.sample_winch(t)
        current_delta = float(ref_delta if measured_delta_m is None else measured_delta_m)
        query_t = t + (self.config.preclosure_lead_s if (clamping and not loaded) else 0.0)
        vel_cmd = joint_winch_velocity(
            mission, query_t, current_delta, self.kinematics.v_max,
            clamping=clamping, loaded=loaded,
        )
        if self.config.command_mode == 'position':
            vel_cmd = float(np.clip(ref_rate, -self.kinematics.v_max, self.kinematics.v_max))
        gap_target = float(self.kinematics.gap_width(ref_delta))
        return ActuatorCommand(
            delta_target_m=float(np.clip(ref_delta, 0.0, self.kinematics.delta_max)),
            delta_dot_m_s=float(vel_cmd),
            gap_target_m=gap_target,
            clamping=clamping,
            loaded=bool(loaded),
            mode=self.config.command_mode,
        )
