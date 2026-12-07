"""Shared SI-unit capture timing and friction-cone preload model."""
from dataclasses import dataclass
import numpy as np


MAX_PAYLOAD_MASS_KG = .50


@dataclass(frozen=True)
class CaptureDynamics:
    mass: float
    speed: float
    friction: float = 1.1
    stiffness: float = 300.
    gravity: float = 9.8015

    def __post_init__(self):
        if (not np.isfinite([self.mass, self.speed, self.friction, self.stiffness, self.gravity]).all()
                or self.mass < 0. or self.speed < 0. or min(self.friction, self.stiffness, self.gravity) <= 0.):
            raise ValueError('Invalid capture dynamics')

    @property
    def build_time(self):
        # Tendon/soft-contact settling plus impulse dissipation, not a timeout extension.
        return .06 + .08*np.clip(self.mass*self.speed/.30, 0., 1.)

    @property
    def force(self):
        # Two opposing contacts share gravity and the axial stopping impulse.
        demand = self.mass*np.hypot(self.gravity, self.speed/self.build_time)
        return 1.35*demand/(2.*self.friction)

    def dwell(self, travel, speed_limit):
        return max(0., travel)/max(.75*speed_limit, 1e-6) + self.build_time

    def lead(self, measured_speed, requested_speed):
        # Advect the actuator delay by the measured/commanded speed discrepancy.
        return float(np.clip(self.build_time + .12*(measured_speed-requested_speed)
                             /max(requested_speed, .2), .02, .20))

    def preclosure_lead(self, base_lead, measured_speed):
        # At slow entry, early squeeze pushes the target before bilateral capture.
        slow_correction = .14*np.clip((.6-self.speed)/.2, 0., 1.)
        return float(np.clip(base_lead-slow_correction+self.lead(measured_speed, self.speed)-.06,
                             .06, 1.2))

    def ramp(self, elapsed, nominal=12.):
        u = np.clip(elapsed/self.build_time, 0., 1.)
        return max(nominal, self.force)*(u*u*(3.-2.*u))
