"""Body and gripper references for a forward, upright box grasp."""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np

# Legacy level calibration: Mid360 IMU odom point minus midpoint
# of the two *rod bottoms*. The anchor midpoint is 0.10 m higher and cannot
# be used for external box closure.
ODOM_MINUS_TIP_BODY = np.array([-.00891, .02329, .35230])


def rotz(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.]])


@dataclass
class JointPlan:
    trajectory: object
    yaw: float
    grasp_time: float
    end_time: float
    grasp_center: np.ndarray
    initial_yaw: float | None = None
    yaw_duration: float = 1.
    yaw_trajectory: object | None = None

    def sample(self, t):
        p, v, a = self.trajectory(t)
        if self.yaw_trajectory is not None:
            heading, rate, _ = self.yaw_trajectory(t)
            return p, v, a, float(heading[0]), float(rate[0])
        if self.initial_yaw is None:
            return p, v, a, self.yaw, 0.
        u = float(np.clip(t / self.yaw_duration, 0., 1.))
        blend = u**3 * (10. - 15.*u + 6.*u*u)
        rate = 30.*u*u*(1.-u)**2 / self.yaw_duration
        difference = self.yaw - self.initial_yaw
        return p, v, a, self.initial_yaw + blend*difference, rate*difference


class CompositeTrajectory:
    def __init__(self, approach, retreat, approach_end, grasp_time, axis_velocity=None,
                 *, contact_coast_s=0., contact_brake_s=.5):
        self.approach, self.retreat = approach, retreat
        self.approach_end, self.grasp_time = approach_end, grasp_time
        self.knots = np.array([0., approach_end, grasp_time,
                               grasp_time + float(retreat.knots[-1])])
        self.grasp_position = approach(approach_end)[0]
        self.axis_velocity = np.zeros(3) if axis_velocity is None else np.asarray(axis_velocity)
        self.coast_s, self.brake_s = contact_coast_s, contact_brake_s

    def __call__(self, t):
        if t < self.approach_end:
            return self.approach(t)
        if t < self.grasp_time:
            dt = t-self.approach_end
            return self.grasp_position + self.axis_velocity*dt, self.axis_velocity.copy(), np.zeros(3)
        if np.linalg.norm(self.axis_velocity) > 0:
            elapsed = max(t-self.grasp_time, 0.)
            run_distance = self.axis_velocity * (self.grasp_time-self.approach_end)
            if elapsed < self.coast_s:
                return (self.grasp_position + run_distance + self.axis_velocity*elapsed,
                        self.axis_velocity.copy(), np.zeros(3))
            coast = min(elapsed, self.coast_s)
            duration = self.brake_s
            dt = min(elapsed-coast, duration)
            p=self.grasp_position+run_distance+self.axis_velocity*(coast+dt-dt*dt/(2*duration))
            v=self.axis_velocity*(1-dt/duration) if dt<duration else np.zeros(3)
            a=-self.axis_velocity/duration if dt<duration else np.zeros(3)
            return p,v,a
        return self.retreat(t - self.grasp_time)


def plan_forward(start_position, start_velocity, box_center, box_yaw, *,
                 axial_offset=0., approach_s=3.0, final_s=2.0,
                 settle_s=.5, retreat_s=2.0, grasp_speed=0.,
                 pregrasp_offset=(-.28, 0., .10), grasp_z_offset=0., initial_yaw=None,
                 contact_coast_s=0., contact_brake_s=.5, simulation_fast=False,
                 contact_run_s=0.):
    """Generate a 3D MINCO reference and explicit closure time.

    This assumes a level vehicle, a horizontal box, and available side clearance.
    The caller must still check the actual two-tip grasp window and obstacles.
    """
    from .minco import MinimumJerk
    start = np.asarray(start_position, dtype=float).reshape(3)
    velocity = np.asarray(start_velocity, dtype=float).reshape(3)
    center = np.asarray(box_center, dtype=float).reshape(3)
    if not np.all(np.isfinite(np.r_[start, velocity, center, box_yaw])):
        raise ValueError('Nonfinite planning state')
    limits = [approach_s, final_s, settle_s, retreat_s, contact_brake_s, contact_coast_s, grasp_speed]
    if (not np.all(np.isfinite(limits)) or min(limits[:5]) <= 0 or contact_coast_s < 0
            or not 0 <= grasp_speed <= (2. if simulation_fast else .5)):
        raise ValueError('Invalid trajectory durations or grasp speed')
    if not np.isfinite(contact_run_s) or not 0. <= contact_run_s <= .8 or (
            contact_run_s and (not simulation_fast or grasp_speed <= 0.)):
        raise ValueError('Constant-speed entry is only available for moving fast simulation grasps')
    R = rotz(box_yaw)
    tip_center = center + R @ np.array([axial_offset, 0., grasp_z_offset])
    grasp_odom = tip_center + R @ ODOM_MINUS_TIP_BODY
    pregrasp = grasp_odom + R @ np.asarray(pregrasp_offset, dtype=float)
    retreat = grasp_odom + R @ np.array([-.35, 0., .28])
    arrival = approach_s + final_s
    axis_velocity = R @ np.array([grasp_speed,0.,0.])
    entry = grasp_odom - axis_velocity * contact_run_s
    if contact_run_s:
        approach = MinimumJerk(np.stack([start, entry]), [arrival], start_velocity=velocity,
                               end_velocity=axis_velocity)
    else:
        approach = MinimumJerk(np.stack([start, pregrasp, grasp_odom]),
                               [approach_s, final_s], start_velocity=velocity, end_velocity=axis_velocity)
    departure = MinimumJerk(np.stack([grasp_odom, retreat]), [retreat_s])
    grasp_time = arrival + contact_run_s if grasp_speed else arrival + settle_s
    trajectory = CompositeTrajectory(approach, departure, arrival, grasp_time, axis_velocity,
                                     contact_coast_s=contact_coast_s, contact_brake_s=contact_brake_s)
    target_yaw = float(box_yaw)
    if initial_yaw is not None:
        if not np.isfinite(initial_yaw):
            raise ValueError('Initial yaw must be finite')
        target_yaw = initial_yaw + math.atan2(math.sin(box_yaw-initial_yaw), math.cos(box_yaw-initial_yaw))
    return JointPlan(trajectory, target_yaw, grasp_time,
                     float(trajectory.knots[-1]), tip_center, initial_yaw, float(approach_s))


def plan_retreat(position, velocity, box_yaw, *, lift_m=.22, forward_m=.35,
                 lift_s=1.8, retreat_s=2.2, lift_forward_m=0.):
    """Replan departure from the measured loaded state, preserving its velocity."""
    from .minco import MinimumJerk
    p=np.asarray(position,dtype=float).reshape(3)
    v=np.asarray(velocity,dtype=float).reshape(3)
    R=rotz(box_yaw)
    # Continue along the incoming axis after lifting. Pulling backward can
    # slide the two rods off a box before the winch finishes tightening.
    return MinimumJerk(np.stack([p,p+R@[lift_forward_m,0.,lift_m],p+R@[forward_m,0.,lift_m+.08]]),
                        [lift_s,retreat_s],start_velocity=v)
