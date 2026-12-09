"""DJI M2006 + C610 spool mapping, current-based grasp detection, and I^2*t thermal guard.

Designed for dynamic aerial grasping with relative approach speed:
1. Separates startup PID acceleration current spikes from true object contact
   via median+LPF filtering, startup blanking, free-running friction compensation,
   and low-speed stall gating (`|delta_dot| <= stall_speed_thresh_m_s`).
2. Separates true object grasp from empty-jaw end-stop stall via a calibrated
   valid stroke window `[contact_delta_min_m, empty_close_delta_m - empty_margin_m]`.
3. Switches from peak closing current limit (`max_close_current_raw`) to a safe
   continuous holding current limit (`hold_current_raw`) upon confirmation, while
   tracking a cooling I^2*t thermal model (since M2006 lacks an internal NTC sensor).
4. Monitors mid-air payload slip / drop (`CONFIRMED -> LOAD_LOST`) via stroke
   bottoming-out or sustained torque/current collapse.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math


C610_RAW_PER_AMP = 1000.0  # DJI C610 protocol: [-10000, 10000] <-> [-10.0 A, 10.0 A]
M2006_ENCODER_COUNTS = 8192


@dataclass(frozen=True)
class SpoolMappingConfig:
    calibrated: bool = False
    gear_ratio: float = 36.0
    spool_radius_m: float | None = None
    direction: int = 1  # +1 or -1: motor shaft rotation sign corresponding to +delta (closing)
    delta_max_m: float | None = None
    empty_close_delta_m: float | None = None
    v_max_m_s: float | None = None
    max_encoder_step_counts: int = 3500  # Guard against missed CAN frames (> ~0.43 motor rev/sample)

    def is_valid(self) -> bool:
        return (
            bool(self.calibrated)
            and self.direction in (-1, 1)
            and self.gear_ratio > 0.0
            and self.spool_radius_m is not None and self.spool_radius_m > 1e-4
            and self.delta_max_m is not None and self.delta_max_m > 1e-3
            and self.empty_close_delta_m is not None and 0.0 < self.empty_close_delta_m <= self.delta_max_m + 1e-6
            and self.v_max_m_s is not None and self.v_max_m_s > 1e-3
        )


class EncoderUnwrapper:
    """Multi-turn encoder unwrapper with packet-drop / jump fault detection."""

    def __init__(self, max_step_counts: int = 3500):
        self.max_step_counts = int(max_step_counts)
        self.initialized = False
        self.last_raw = 0
        self.total_counts = 0
        self.zero_offset_counts = 0
        self.homed = False
        self.jump_fault = False

    def set_zero_here(self, raw_encoder: int | None = None):
        if raw_encoder is not None:
            self.last_raw = int(raw_encoder) % M2006_ENCODER_COUNTS
            self.initialized = True
        self.total_counts = 0
        self.zero_offset_counts = 0
        self.homed = self.initialized
        self.jump_fault = False

    def anchor_at_net_counts(self, expected_net_counts: int):
        """Anchor current physical position to `expected_net_counts` (e.g. empty-close end-stop)."""
        if not self.initialized:
            raise RuntimeError('Cannot anchor encoder before receiving first CAN sample')
        self.zero_offset_counts = int(self.total_counts) - int(expected_net_counts)
        self.homed = True
        self.jump_fault = False

    def update(self, raw_encoder: int) -> int:
        enc = int(raw_encoder) % M2006_ENCODER_COUNTS
        if not self.initialized:
            self.last_raw = enc
            self.initialized = True
            return 0
        diff = enc - self.last_raw
        if diff > M2006_ENCODER_COUNTS // 2:
            diff -= M2006_ENCODER_COUNTS
        elif diff < -(M2006_ENCODER_COUNTS // 2):
            diff += M2006_ENCODER_COUNTS
        if abs(diff) > self.max_step_counts:
            self.jump_fault = True
        self.total_counts += diff
        self.last_raw = enc
        return self.total_counts - self.zero_offset_counts


class SpoolMapper:
    """Converts between M2006 output shaft kinematics and tendon travel `delta_m`."""

    def __init__(self, cfg: SpoolMappingConfig):
        self.cfg = cfg
        if self.cfg.direction not in (-1, 1):
            raise ValueError('SpoolMappingConfig.direction must be +1 or -1')
        self.unwrapper = EncoderUnwrapper(cfg.max_encoder_step_counts)

    @property
    def radius_m(self) -> float:
        if self.cfg.spool_radius_m is None or self.cfg.spool_radius_m <= 0.0:
            raise RuntimeError('Spool radius is not calibrated')
        return float(self.cfg.spool_radius_m)

    def counts_to_output_rad(self, net_counts: int) -> float:
        motor_rad = (float(net_counts) / float(M2006_ENCODER_COUNTS)) * (2.0 * math.pi)
        return motor_rad / float(self.cfg.gear_ratio)

    def counts_to_delta_m(self, net_counts: int) -> float:
        return float(self.cfg.direction) * self.counts_to_output_rad(net_counts) * self.radius_m

    def motor_rpm_to_delta_dot_m_s(self, motor_rpm: float) -> float:
        output_rad_s = (float(motor_rpm) / float(self.cfg.gear_ratio)) * (2.0 * math.pi / 60.0)
        return float(self.cfg.direction) * output_rad_s * self.radius_m

    def delta_to_output_rad(self, delta_m: float) -> float:
        return float(self.cfg.direction) * float(delta_m) / self.radius_m

    def delta_to_net_counts(self, delta_m: float) -> int:
        output_rad = self.delta_to_output_rad(delta_m)
        motor_rad = output_rad * float(self.cfg.gear_ratio)
        return int(round(motor_rad / (2.0 * math.pi) * float(M2006_ENCODER_COUNTS)))

    def delta_dot_to_output_rpm(self, delta_dot_m_s: float) -> float:
        output_rad_s = float(self.cfg.direction) * float(delta_dot_m_s) / self.radius_m
        return output_rad_s * 60.0 / (2.0 * math.pi)


@dataclass(frozen=True)
class CurrentGraspConfig:
    # Current filtering & baseline subtraction (in Amperes, 1 A = 1000 C610 raw units)
    lpf_cutoff_hz: float = 15.0
    coulomb_friction_amp: float = 0.25
    viscous_amp_per_m_s: float = 0.80
    # Optional position-dependent empty elastic restoring current curve I_empty(|theta_out_deg|).
    # Measured on real tensegrity claw (2026-12-08): 0°->0.05A, 253°->0.56A, 434°->0.82A, 671°->1.93A.
    empty_baseline_deg_knots: tuple = ()
    empty_baseline_amp_knots: tuple = ()
    startup_blanking_s: float = 0.07

    # 4-way grasp confirmation thresholds (universal across wide & narrow objects via I_empty(theta))
    contact_current_thresh_amp: float = 0.70       # Residual current threshold above empty baseline [A]
    min_absolute_current_amp: float = 1.05         # Minimum absolute filtered current for confirmation [A]
    release_current_hysteresis_amp: float = 0.45
    stall_speed_thresh_m_s: float = 0.035
    contact_delta_min_m: float = 0.015             # ~57 deg: supports wide objects stopped early
    empty_close_delta_m: float = 0.1768
    empty_stroke_margin_m: float = 0.011           # ~42 deg margin (<629 deg): supports narrow objects while rejecting empty end-stop
    confirm_hold_s: float = 0.06

    # Mid-air slip / drop detection during HOLD
    drop_current_thresh_amp: float = 0.95
    slip_stroke_margin_m: float = 0.008
    drop_confirm_s: float = 0.12

    # Current limits & cooling I^2*t thermal model (dE/dt = I^2 - E / tau)
    max_close_current_raw: int = 5000   # 5.0 A peak during fast closure & preload
    hold_current_raw: int = 2600        # 2.6 A continuous clamp hold after confirmation
    open_current_raw: int = 2500        # 2.5 A max during pre-positioning / opening
    thermal_tau_s: float = 15.0
    thermal_limit_a2s: float = 110.0    # ~2.7 A continuous equilibrium or short 5 A bursts


@dataclass(frozen=True)
class GraspDetectSnapshot:
    state: str
    confirmed: bool
    empty_limit: bool
    load_lost: bool
    thermal_fault: bool
    filtered_current_amp: float
    residual_current_amp: float
    thermal_ratio: float
    allowed_current_raw: int


class M2006GraspDetector:
    """Stateful current + stroke + stall grasp detector with thermal & drop protection."""

    STATE_IDLE = 'IDLE'
    STATE_SEEK = 'SEEK'
    STATE_CANDIDATE = 'CONTACT_CANDIDATE'
    STATE_CONFIRMED = 'CONFIRMED'
    STATE_EMPTY_LIMIT = 'EMPTY_LIMIT'
    STATE_LOAD_LOST = 'LOAD_LOST'
    STATE_THERMAL_FAULT = 'THERMAL_FAULT'

    def __init__(self, cfg: CurrentGraspConfig | None = None, *, direction: int = 1):
        self.cfg = CurrentGraspConfig() if cfg is None else cfg
        if direction not in (-1, 1):
            raise ValueError('direction must be +1 or -1')
        self.direction = int(direction)
        self._median_buf: deque[float] = deque(maxlen=3)
        self.filtered_current_amp = 0.0
        self.residual_current_amp = 0.0
        self.thermal_energy_a2s = 0.0
        self.state = self.STATE_IDLE
        self._close_started_s: float | None = None
        self._candidate_since_s: float | None = None
        self._drop_since_s: float | None = None
        self._last_stamp_s: float | None = None

    def reset(self, *, preserve_thermal: bool = True):
        self._median_buf.clear()
        self.filtered_current_amp = 0.0
        self.residual_current_amp = 0.0
        if not preserve_thermal:
            self.thermal_energy_a2s = 0.0
        self.state = self.STATE_IDLE
        self._close_started_s = None
        self._candidate_since_s = None
        self._drop_since_s = None
        self._last_stamp_s = None

    def _median3(self, sample: float) -> float:
        self._median_buf.append(float(sample))
        vals = sorted(self._median_buf)
        return vals[len(vals) // 2]

    def _empty_elastic_amp(self, delta_m: float, output_deg: float | None) -> float:
        deg_knots = self.cfg.empty_baseline_deg_knots
        amp_knots = self.cfg.empty_baseline_amp_knots
        if len(deg_knots) >= 2 and len(deg_knots) == len(amp_knots):
            if output_deg is not None:
                x = abs(float(output_deg))
            else:
                # Infer normalized progress along empty_close_delta_m -> last knot degree
                ratio = max(0.0, min(1.2, float(delta_m) / max(1e-4, self.cfg.empty_close_delta_m)))
                x = ratio * float(deg_knots[-1])
            if x <= float(deg_knots[0]):
                return float(amp_knots[0])
            for i in range(len(deg_knots) - 1):
                x0, x1 = float(deg_knots[i]), float(deg_knots[i + 1])
                y0, y1 = float(amp_knots[i]), float(amp_knots[i + 1])
                if x <= x1 or i == len(deg_knots) - 2:
                    u = 0.0 if abs(x1 - x0) < 1e-9 else max(0.0, min(1.2, (x - x0) / (x1 - x0)))
                    return y0 + u * (y1 - y0)
        return 0.0

    def update(self, *, stamp_s: float, current_raw: int, delta_m: float,
               delta_dot_m_s: float, phase_cmd: str,
               output_deg: float | None = None) -> GraspDetectSnapshot:
        """Advance detector by one feedback tick.

        `phase_cmd` must be one of `'STOP'`, `'OPEN'`, `'CLOSE'`, `'HOLD'`.
        """
        now = float(stamp_s)
        dt = 0.01 if self._last_stamp_s is None else max(0.0, min(0.2, now - self._last_stamp_s))
        self._last_stamp_s = now

        # Signed current in closing (+delta) direction
        closing_amp = float(self.direction) * (float(current_raw) / C610_RAW_PER_AMP)
        despiked_amp = self._median3(closing_amp)
        alpha = 1.0 - math.exp(-2.0 * math.pi * max(1.0, self.cfg.lpf_cutoff_hz) * max(dt, 1e-4))
        self.filtered_current_amp += alpha * (despiked_amp - self.filtered_current_amp)

        # Cooling I^2*t thermal model (uses total current magnitude regardless of sign)
        abs_amp = abs(float(current_raw) / C610_RAW_PER_AMP)
        decay = math.exp(-dt / max(1.0, self.cfg.thermal_tau_s))
        self.thermal_energy_a2s = self.thermal_energy_a2s * decay + (abs_amp * abs_amp) * dt
        thermal_ratio = self.thermal_energy_a2s / max(1e-3, self.cfg.thermal_limit_a2s)

        # Subtract position-dependent empty elastic torque baseline + dynamic friction
        elastic_amp = self._empty_elastic_amp(delta_m, output_deg)
        has_elastic_curve = len(self.cfg.empty_baseline_deg_knots) >= 2
        if has_elastic_curve:
            visc_amp = self.cfg.viscous_amp_per_m_s * max(0.0, float(delta_dot_m_s))
            free_amp = elastic_amp + visc_amp
        else:
            free_amp = 0.0
            if delta_dot_m_s > 0.005:
                free_amp = self.cfg.coulomb_friction_amp + self.cfg.viscous_amp_per_m_s * delta_dot_m_s
            elif self.filtered_current_amp > 0.0:
                free_amp = 0.5 * self.cfg.coulomb_friction_amp
        self.residual_current_amp = self.filtered_current_amp - free_amp

        if thermal_ratio >= 1.0:
            self.state = self.STATE_THERMAL_FAULT
            return self._snapshot(thermal_ratio)

        cmd = str(phase_cmd).upper()
        if cmd in ('STOP', 'OPEN'):
            self.state = self.STATE_IDLE
            self._close_started_s = None
            self._candidate_since_s = None
            self._drop_since_s = None
            return self._snapshot(thermal_ratio)

        # Active closing or holding
        if self._close_started_s is None:
            self._close_started_s = now
            if self.state == self.STATE_IDLE:
                self.state = self.STATE_SEEK

        in_blanking = (now - self._close_started_s) < self.cfg.startup_blanking_s
        stalled = abs(float(delta_dot_m_s)) <= self.cfg.stall_speed_thresh_m_s
        max_valid_delta = self.cfg.empty_close_delta_m - self.cfg.empty_stroke_margin_m
        in_valid_stroke = self.cfg.contact_delta_min_m <= float(delta_m) <= max_valid_delta
        at_empty_endstop = float(delta_m) > max_valid_delta

        if self.state in (self.STATE_IDLE, self.STATE_SEEK, self.STATE_CANDIDATE):
            if not in_blanking and stalled and at_empty_endstop and (
                self.filtered_current_amp >= self.cfg.min_absolute_current_amp
                or self.residual_current_amp >= self.cfg.contact_current_thresh_amp
            ):
                # Jaws closed all the way to the empty mechanical/elastic limit without hitting an object!
                self.state = self.STATE_EMPTY_LIMIT
                self._candidate_since_s = None
            elif (
                not in_blanking
                and stalled
                and in_valid_stroke
                and self.residual_current_amp >= self.cfg.contact_current_thresh_amp
                and self.filtered_current_amp >= self.cfg.min_absolute_current_amp
            ):
                if self._candidate_since_s is None:
                    self._candidate_since_s = now
                    self.state = self.STATE_CANDIDATE
                elif (now - self._candidate_since_s) >= self.cfg.confirm_hold_s:
                    self.state = self.STATE_CONFIRMED
                    self._drop_since_s = None
            else:
                # Debounce requires a continuous stall even if residual current stays high.
                self._candidate_since_s = None
                if self.state == self.STATE_CANDIDATE and (
                    self.residual_current_amp < self.cfg.release_current_hysteresis_amp
                    or not in_valid_stroke
                ):
                    self.state = self.STATE_SEEK

        elif self.state == self.STATE_CONFIRMED:
            # Mid-air slip / drop monitoring:
            # 1) Jaws slipped past object onto empty end-stop, OR
            # 2) Clamping current collapsed below drop threshold for drop_confirm_s.
            slipped_through = float(delta_m) >= (self.cfg.empty_close_delta_m - self.cfg.slip_stroke_margin_m)
            low_current = self.filtered_current_amp < self.cfg.drop_current_thresh_amp
            if slipped_through or low_current:
                if self._drop_since_s is None:
                    self._drop_since_s = now
                elif (now - self._drop_since_s) >= self.cfg.drop_confirm_s:
                    self.state = self.STATE_LOAD_LOST
            else:
                self._drop_since_s = None

        return self._snapshot(thermal_ratio)

    def _snapshot(self, thermal_ratio: float) -> GraspDetectSnapshot:
        if self.state == self.STATE_THERMAL_FAULT:
            limit = 0
        elif self.state == self.STATE_CONFIRMED:
            limit = int(self.cfg.hold_current_raw)
        elif self.state in (self.STATE_SEEK, self.STATE_CANDIDATE):
            limit = int(self.cfg.max_close_current_raw)
        elif self.state == self.STATE_EMPTY_LIMIT:
            limit = 0
        else:
            limit = int(self.cfg.open_current_raw)
        return GraspDetectSnapshot(
            state=self.state,
            confirmed=(self.state == self.STATE_CONFIRMED),
            empty_limit=(self.state == self.STATE_EMPTY_LIMIT),
            load_lost=(self.state == self.STATE_LOAD_LOST),
            thermal_fault=(self.state == self.STATE_THERMAL_FAULT),
            filtered_current_amp=float(self.filtered_current_amp),
            residual_current_amp=float(self.residual_current_amp),
            thermal_ratio=float(thermal_ratio),
            allowed_current_raw=limit,
        )
