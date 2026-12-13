"""Plan one pickup followed by corridor-constrained loaded delivery."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

from .joint_optimizer import JointOptPlan, joint_winch_velocity, optimize_joint_grasp
from .minco import MinimumJerk
from .se3_envelope import curve_separation
from .planning import rotz
from .winch_kinematics import default_kinematics
from .safe_corridor import _bezier, _norm_bound, _constrain_spline, _subdivide, corridor_flight, curve_clear, inflate


@dataclass
class GraspMission:
    pickup: JointOptPlan
    transfer: MinimumJerk
    transfer_corridors: np.ndarray
    approach: MinimumJerk | None = None
    approach_corridors: np.ndarray | None = None
    solve_time_ms: float = 0.
    preload_force: float = 12.
    payload_mass: float = .15
    grip_friction: float | None = None
    transfer_winch: MinimumJerk | None = None
    loaded_start_time: float | None = None
    loaded_mode: str = 'fallback'
    approach_yaw: MinimumJerk | None = None

    @property
    def offset(self):
        return 0. if self.approach is None else float(self.approach.knots[-1])

    @property
    def grasp_time(self):
        return self.offset+self.pickup.grasp_time

    @property
    def firm_time(self):
        return self.offset+self.pickup.firm_time

    @property
    def transfer_time(self):
        return self.offset+(self.pickup.end_time if self.loaded_start_time is None else self.loaded_start_time)

    @property
    def end_time(self):
        return self.transfer_time+self.transfer.knots[-1]

    @property
    def yaw(self):
        return self.pickup.yaw

    @property
    def grasp_center(self):
        return self.pickup.grasp_center

    @property
    def contact_center(self):
        return self.pickup.contact_center

    @property
    def yaw_duration(self):
        return self.offset+self.pickup.yaw_duration

    @property
    def warm_start_params(self):
        return self.pickup.warm_start_params

    @property
    def open_delta(self):
        return self.pickup.open_delta

    def sample_winch(self, t):
        if t < self.offset:
            return self.pickup.sample_winch(0.)[0], 0.
        if self.transfer_winch is not None and t >= self.transfer_time:
            position, speed, _ = self.transfer_winch(t-self.transfer_time)
            return float(position[0]), float(speed[0])
        return self.pickup.sample_winch(min(t-self.offset, self.pickup.end_time))

    def closing_winch_velocity(self, t, delta, speed_limit, force, max_force, delta_limit):
        """Build tendon preload before the load-confirmed flight transition."""
        tracking = joint_winch_velocity(self, t+.04, delta, speed_limit, clamping=True, loaded=True)
        dynamics = getattr(getattr(self, 'pickup', None), 'capture_dynamics', None)
        target = (dynamics.ramp(t-self.grasp_time, self.preload_force)
                  if dynamics is not None else self.preload_force)
        preload = .02*(min(target, max_force)-force)
        remaining = max(0., delta_limit-delta)
        return float(np.clip(max(tracking, preload), 0., min(speed_limit, .15, remaining/.04)))

    def loaded_winch_velocity(self, t, delta, speed_limit, force, max_force, delta_limit):
        """Maintain grip preload during loaded flight without commanding release."""
        feedforward = joint_winch_velocity(self, t, delta, speed_limit, clamping=True, loaded=True)
        target_force = self.preload_force
        if self.grip_friction is not None and t >= self.transfer_time:
            # Reserve friction for the inertial load in the planned maneuver.
            _, _, acceleration = self.transfer(t-self.transfer_time+.08)
            target_force += self.payload_mass*np.linalg.norm(acceleration)/(2.*self.grip_friction)
        preload = .008*(min(target_force, max_force) - force)
        remaining = max(0., delta_limit-delta)
        return float(np.clip(max(feedforward, preload), 0., min(speed_limit, .05, remaining/.04)))

    def sample(self, t):
        return self.execution_sample(t, lift_allowed=True)

    def execution_sample(self, t, *, lift_allowed):
        t = max(0., t)
        if t < self.offset:
            yaw = self.pickup.sample(0.)[3]
            yaw_rate = 0.
            if self.approach_yaw is not None:
                heading, rate, _ = self.approach_yaw(t)
                yaw, yaw_rate = float(heading[0]), float(rate[0])
            return (*self.approach(t), yaw, yaw_rate)
        if t >= self.transfer_time and lift_allowed:
            return (*self.transfer(t-self.transfer_time), self.yaw, 0.)
        return self.pickup.execution_sample(t-self.offset, lift_allowed=lift_allowed)


def _inside_flight_radius(coefficients, center, flight_radius=3.):
    center = np.asarray(center)
    control = _bezier(coefficients)
    radius = np.linalg.norm(control[..., :2]-center[:2], axis=-1)
    return np.all(radius <= flight_radius) and np.all((control[..., 2] >= .1) & (control[..., 2] <= 3.))


def plan_grasp_delivery(start, velocity, center, yaw, delivery_goal, *,
                        obstacles, table_height, box_half_size, preload_force=12.,
                        transfer_speed_limit=.90, transfer_acceleration_limit=1.2,
                        retime_transfer=False, approach_speed_limit=2., grip_friction=None,
                        grip_force_limit=50., grip_stiffness=None, lift_through_speed=0.,
                        flight_radius=3., loaded_departure_forward=0., coupled_pickup=True, tip_depth=0.,
                        **pickup_options):
    started = perf_counter()
    if not np.isfinite(loaded_departure_forward) or loaded_departure_forward < 0.:
        raise ValueError('Loaded departure distance must be finite and nonnegative')
    if not np.isfinite(flight_radius) or flight_radius <= .05:
        raise ValueError('Flight radius must be finite and greater than 0.05 m')
    if not np.isfinite(preload_force) or preload_force < 0.:
        raise ValueError('Preload force must be finite and nonnegative')
    if not 0. <= lift_through_speed <= min(.8, transfer_speed_limit):
        raise ValueError('Lift-through speed must be between zero and the supported handoff speed')
    payload_mass = pickup_options.get('payload_mass', .15)
    if lift_through_speed > 0. and loaded_departure_forward > 0.:
        # Leave forward velocity at firm contact so a C2 loaded continuation
        # can brake the incoming acceleration without first reversing.
        momentum = np.clip((payload_mass-.18)/.10, 0., 1.)
        carry_speed = max(lift_through_speed, .65*pickup_options.get('grasp_speed', .03)*momentum)
        pickup_options.setdefault('firm_min_forward_speed', min(.8, max(.05, carry_speed)))
        if carry_speed > .25:
            # Keep the pickup endpoint beyond the captured load's forward motion.
            required_forward = .25+.35*carry_speed
            pickup_options['lift_forward'] = max(pickup_options.get('lift_forward') or 0., required_forward)
    if grip_stiffness is not None and (grip_friction is None or not np.isfinite(grip_stiffness)
                                       or grip_stiffness <= 0.):
        raise ValueError('Loaded winch trajectory requires a positive calibrated grip stiffness and friction')
    if grip_friction is not None:
        if (not np.isfinite([grip_friction, grip_force_limit]).all() or grip_friction <= 0.
                or grip_force_limit <= preload_force or payload_mass <= 0.):
            raise ValueError('Invalid friction or force reserve for loaded transfer')
        max_acceleration = 2.*grip_friction*(grip_force_limit-preload_force)/payload_mass
        transfer_acceleration_limit = min(transfer_acceleration_limit, max_acceleration)
    if grip_friction is not None:
        pickup_options.setdefault('grip_friction', grip_friction)
    if grip_stiffness is not None:
        pickup_options.setdefault('grip_stiffness', grip_stiffness)
    center, start, goal = (np.asarray(p, dtype=float).reshape(3) for p in (center, start, delivery_goal))
    size = np.asarray(box_half_size, dtype=float)
    kin = pickup_options.get('kinematics') or default_kinematics()
    available_compression = 2.*size[1]-kin.gap_width(kin.delta_max)
    if grip_friction is not None and available_compression < pickup_options.get('grip_compression', .008):
        # A narrow object cannot develop the requested squeeze before travel
        # saturation. Reserve grip for lateral loading during delivery turns.
        transfer_speed_limit = min(transfer_speed_limit, 1.)
    # Conservative reference-point offsets for the local airframe and rods.
    # Increase the loaded footprint by the payload half-diagonal and height.
    bare = np.array([[.39, .39, .40], [.39, .39, .24]])
    loaded = bare.copy()
    loaded[0, :2] += np.linalg.norm(size[:2])
    loaded[1, :2] += np.linalg.norm(size[:2])
    loaded[0, 2] += size[2]
    bare_obstacles = inflate(obstacles, bare)
    loaded_obstacles = inflate(obstacles, loaded)
    # The local pickup optimizer checks actual rod-to-table clearance. Cruise
    # segments use the full envelope plus clearance above the support plane.
    horizontal = center[:2]
    bounds = np.array([[*(horizontal-flight_radius+.05), table_height+bare[0, 2]+.02],
                       [*(horizontal+flight_radius-.05), 3.]])
    # The initial aircraft can be a few millimetres below the conservative
    # cruise plane while clear of the finite support table. Admit that measured
    # boundary without lowering the loaded-flight envelope.
    bounds[0, 2] = min(bounds[0, 2], max(table_height+bare[0, 2], start[2]))
    loaded_bounds = bounds.copy()
    loaded_bounds[0, 2] = table_height+loaded[0, 2]+.02
    if (not np.isfinite(goal).all() or np.linalg.norm(goal[:2]-horizontal) > flight_radius
            or not loaded_bounds[0, 2] <= goal[2] <= loaded_bounds[1, 2]):
        raise ValueError('Delivery goal lies outside the loaded flight envelope')

    def pickup_from(position, speed, options):
        options = dict(options)
        if coupled_pickup and len(obstacles):
            options.setdefault('obstacles', obstacles)
            options.setdefault('collision_envelope', loaded)
        return optimize_joint_grasp(position, speed, center, yaw, box_half_size=size,
                                    table_height=table_height, approach_speed_limit=approach_speed_limit,
                                    tip_depth=tip_depth, **options)

    def pickup_clear(pickup):
        if pickup is None:
            return False
        coeff = pickup.curve.coefficients[:, :, :3]
        if not _inside_flight_radius(coeff, center, flight_radius):
            return False
        if coupled_pickup:
            return curve_separation(pickup, obstacles, loaded) >= .002
        return (curve_clear(coeff[:2], bare_obstacles)
                and curve_clear(coeff[2:], loaded_obstacles))

    forward = rotz(yaw)[:, 0]
    # Obstacles behind the target need an aligned local entry even when an
    # oblique direct polynomial happens to pass its collision certificate.
    inbound_obstacle = any((box[1]-center) @ forward < -.4 for box in obstacles)
    if inbound_obstacle:
        approach_speed_limit = min(approach_speed_limit, max(.8, pickup_options.get('grasp_speed', .03)))
    def yaw_flight(flight):
        initial = pickup_options.get('initial_yaw')
        initial = yaw if initial is None else initial
        # Work in one unwrapped chart and follow the shortest angular arc.
        initial = yaw-np.arctan2(np.sin(yaw-initial), np.cos(yaw-initial))
        end = float(flight.knots[-1])
        boundary = dict(start_velocity=[pickup_options.get('initial_yaw_rate', 0.)],
                        start_acceleration=[pickup_options.get('initial_yaw_acceleration', 0.)])
        optimal = MinimumJerk([[initial], [yaw]], [end], **boundary)
        # The optimized yaw waypoints lie on the same physical knot clock.
        # Free waypoint elimination gives the global minimum-jerk heading.
        points = np.array([optimal(t)[0] for t in flight.knots])
        return MinimumJerk(points, flight.durations, **boundary)

    def yaw_feasible(flight):
        heading = yaw_flight(flight)
        control = _bezier(heading.coefficients)
        rate = 5.*np.diff(control, axis=1)/heading.durations[:, None, None]
        return _norm_bound(rate) <= pickup_options.get('yaw_rate_limit', 1.5)+1.e-8

    approach = corridors = None
    try:
        pickup = pickup_from(start, velocity, pickup_options)
    except ValueError:
        if not inbound_obstacle:
            raise
        # A blocked nominal entry (including its yaw-rate certificate) must
        # not prevent trying a certified corridor and an aligned local pickup.
        pickup = None
    if not coupled_pickup and not pickup_clear(pickup):
        # A nearby obstacle can block the nominal forward lift even if the
        # inbound route is clear. Try lifting sooner before rerouting the entry.
        grasp_speed = pickup_options.get('grasp_speed', .03)
        for distance in (.20+.16*grasp_speed, .13+.15*grasp_speed):
            candidate = pickup_from(start, velocity, dict(pickup_options, lift_forward=distance,
                                                          warm_start_params=None))
            if pickup_clear(candidate):
                pickup = candidate
                break
    if inbound_obstacle or not pickup_clear(pickup):
        if pickup_options.get('warm_contact_speed_violation') is not None:
            raise ValueError('Hover repair requires a certified direct pickup')
        if abs(pickup_options.get('delta_dot0', 0.)) > 1e-3:
            raise ValueError('Close-range pickup rerouting requires a stationary winch')
        options = dict(pickup_options, start_acceleration=np.zeros(3), initial_yaw=yaw, initial_yaw_rate=0., initial_yaw_acceleration=0., delta_dot0=0.,
                       warm_start_params=None)
        rotation = rotz(yaw)
        kin = options.get('kinematics') or default_kinematics()
        for distance in (.65, .95, 1.25):
            staging = center + rotation @ [-distance, 0., 0.] - rotation @ kin.tip_center_body(0.)
            staging[2] = max(min(start[2], table_height+.85), table_height+.52)
            # Certify the approach with fixed terminal derivatives, then use
            # exactly those derivatives as the local pickup boundary state.
            grasp_speed = pickup_options.get('grasp_speed', .03)
            handoff_speeds = ([min(approach_speed_limit, factor*grasp_speed)
                               for factor in (.85, .55, .4, .2)] if grasp_speed > 1e-3 else []) + [0.]
            for handoff_speed in handoff_speeds:
                handoff_velocity = handoff_speed*rotation[:, 0]
                try:
                    candidate, candidate_corridors = corridor_flight(
                        start, staging, bare_obstacles, bounds, velocity=velocity,
                        acceleration=pickup_options.get('start_acceleration'), speed_limit=approach_speed_limit,
                        end_velocity=handoff_velocity, retime=retime_transfer, coupled_constraint=yaw_feasible)
                    if not _inside_flight_radius(candidate.coefficients, center, flight_radius):
                        continue
                    candidate_pickup = pickup_from(staging, handoff_velocity, options)
                except ValueError:
                    continue
                if pickup_clear(candidate_pickup):
                    approach, corridors, pickup = candidate, candidate_corridors, candidate_pickup
                    break
            if approach is not None:
                break
        else:
            raise ValueError('No clear corridor leading to the pickup maneuver')

    def fit_transfer(candidate, departure=None):
        endpoint, speed, acceleration, *_ = candidate.sample(candidate.end_time)
        if departure is not None:
            endpoint = departure
        kin = pickup_options.get('kinematics') or default_kinematics()
        delta, delta_dot, delta_ddot = (sample[3] for sample in candidate.curve(candidate.end_time))

        def fit_winch(flight):
            # Minimize spool jerk on the same knots as the spatial trajectory.
            # Acceleration along that path determines the winding allowance.
            demand = np.array([np.linalg.norm(flight(t)[2]) for t in flight.knots])
            winding = delta + payload_mass*demand/(2.*grip_friction*grip_stiffness)
            winding[[0, -1]] = delta
            return MinimumJerk(winding[:, None], flight.durations, start_velocity=[delta_dot],
                               start_acceleration=[delta_ddot])

        def winch_feasible(flight):
            control = _bezier(fit_winch(flight).coefficients)
            rate = 5.*np.diff(control, axis=1)/flight.durations[:, None, None]
            return (np.min(control) >= -1.e-8 and np.max(control) <= kin.delta_max+1.e-8
                    and _norm_bound(rate) <= kin.v_max+1.e-8)

        flight, cells = corridor_flight(endpoint, goal, loaded_obstacles, loaded_bounds,
                                        velocity=speed, acceleration=acceleration,
                                        speed_limit=transfer_speed_limit,
                                        acceleration_limit=transfer_acceleration_limit,
                                        retime=retime_transfer,
                                        coupled_constraint=winch_feasible if grip_stiffness is not None else None)
        if not _inside_flight_radius(flight.coefficients, center, flight_radius):
            raise ValueError('Delivery corridor exceeds the flight envelope')
        return flight, cells, fit_winch(flight) if grip_stiffness is not None else None

    transfer, transfer_corridors, transfer_winch = fit_transfer(pickup)
    forward = rotz(yaw)[:, 0]
    direction = goal[:2]-center[:2]
    if lift_through_speed == 0. and direction @ forward[:2] > .65*np.linalg.norm(direction):
        moving_start = start if approach is None else approach(approach.knots[-1])[0]
        moving_velocity = velocity if approach is None else approach(approach.knots[-1])[1]
        moving_options = dict(pickup_options, lift_exit_speed=max(.25, lift_through_speed),
                               lift_min_forward_speed=lift_through_speed, warm_start_params=None)
        if approach is not None:
            moving_options.update(start_acceleration=approach(approach.knots[-1])[2], initial_yaw=yaw, initial_yaw_rate=0., initial_yaw_acceleration=0., delta_dot0=0.)
        uninterrupted = pickup_from(moving_start, moving_velocity, moving_options)
        if pickup_clear(uninterrupted):
            try:
                moving_transfer, moving_cells, moving_winch = fit_transfer(uninterrupted)
            except ValueError:
                pass
            else:
                total = uninterrupted.end_time+moving_transfer.knots[-1]
                critical = ('table_clearance_m', 'winch_travel_m', 'winch_speed_m_s',
                            'minimum_thrust_m_s2', 'maximum_thrust_m_s2')
                meets_lift_speed = uninterrupted.constraint_violations['retreat_reverse_speed_m_s'] < .025
                if ((lift_through_speed > 0. and meets_lift_speed or
                     lift_through_speed == 0. and total < pickup.end_time+transfer.knots[-1]) and all(
                        uninterrupted.constraint_violations[k] < .001 for k in critical)):
                    pickup, transfer, transfer_corridors = uninterrupted, moving_transfer, moving_cells
                    transfer_winch = moving_winch
    loaded_start = None
    mode = 'fallback'
    if lift_through_speed > 0.:
        fallback_transfer = transfer, transfer_corridors, transfer_winch
        position, velocity, acceleration = pickup.curve(pickup.firm_time)
        departure_control = _bezier(pickup.curve.coefficients[-1:, :, :3])[0]
        departure_duration = pickup.end_time-pickup.firm_time
        if loaded_departure_forward > 0.:
            departure = pickup.sample(pickup.end_time)[0].copy()
            advance = loaded_departure_forward-(departure-position[:3]) @ forward
            departure += advance*forward
            try:
                extended_transfer = fit_transfer(pickup, departure)
            except ValueError as exc:
                raise ValueError('Could not connect the requested loaded departure to delivery') from exc
            else:
                transfer, transfer_corridors, transfer_winch = extended_transfer
                departure_control = np.vstack((departure_control, departure))
                departure_duration = max(departure_duration, loaded_departure_forward/max(.5, velocity[:3] @ forward))
        departure_cell = np.stack((departure_control.min(axis=0)-.03, departure_control.max(axis=0)+.03))
        departure_cell[1, 2] = loaded_bounds[1, 2]
        cells = np.concatenate((departure_cell[None], transfer_corridors))
        points = np.vstack((position[:3], [transfer(t)[0] for t in transfer.knots]))
        original_times = np.r_[departure_duration, transfer.durations]
        kin = pickup_options.get('kinematics') or default_kinematics()
        gravity = pickup_options.get('gravity', 9.8015)
        thrust_max = 15.-payload_mass*gravity/pickup_options.get('vehicle_mass', 1.875)
        for departure_scale, scale in ((d, s) for d in (.9, 1., 1.1, 1.25, 1.5, .65, .75, 1.8, 2.2)
                                       for s in (1., 1.1, 1.25, 1.5, 1.8, 2.2)):
            times = original_times.copy()
            times[0] *= departure_scale
            times[1:] *= scale
            flight = MinimumJerk(points, times, start_velocity=velocity[:3], start_acceleration=acceleration[:3])
            if not _constrain_spline(flight, points, cells, velocity[:3], acceleration[:3]):
                continue
            control = _bezier(flight.coefficients)
            dp = 5.*np.diff(control, axis=1)/times[:, None, None]
            ddp = 4.*np.diff(dp, axis=1)/times[:, None, None]
            max_speed = _norm_bound(dp)
            max_acceleration = _norm_bound(ddp)
            if (max_speed > transfer_speed_limit+1e-7 or
                    max_acceleration > transfer_acceleration_limit+1e-7 or
                    not _inside_flight_radius(flight.coefficients, center, flight_radius) or
                    not curve_clear(flight.coefficients, loaded_obstacles)):
                continue
            forward_control = _subdivide(dp[:1] @ forward, 5)
            if loaded_departure_forward > 0. and np.min(forward_control) < -1e-8:
                continue
            winding = np.full(len(points), position[3])
            if grip_stiffness is not None:
                demand = np.array([np.linalg.norm(flight(t)[2]) for t in flight.knots])
                winding += payload_mass*demand/(2.*grip_friction*grip_stiffness)
                winding[[0, -1]] = position[3]
            # Stop the incoming spool derivatives locally. Carrying them over
            # the full departure interval can overshoot the travel limit even
            # when all winding waypoints are feasible.
            reserve = max(0., kin.delta_max-position[3])
            brake_time = min(.08, times[0]/2.,
                             .5*reserve/max(abs(velocity[3]), 1e-9),
                             np.sqrt(reserve/max(abs(acceleration[3]), 1e-9)))
            if brake_time <= 1e-6:
                continue
            brake_delta = position[3]+velocity[3]*brake_time/2.+acceleration[3]*brake_time**2/12.
            brake = MinimumJerk([[position[3]], [brake_delta]], [brake_time],
                                start_velocity=[velocity[3]], start_acceleration=[acceleration[3]])
            winding[0] = brake_delta
            winch_times = times.copy()
            winch_times[0] -= brake_time
            winch = MinimumJerk(winding[:, None], winch_times)
            # Zero knot derivatives keep each preload transition within its
            # endpoint winding values and preserve C2 continuity.
            winch.coefficients = np.concatenate([brake.coefficients]+[
                MinimumJerk(winding[i:i+2, None], [duration]).coefficients
                for i, duration in enumerate(winch_times)])
            winch.durations = np.r_[brake_time, winch_times]
            winch.knots = np.r_[0., np.cumsum(winch.durations)]
            wc = _bezier(winch.coefficients)
            wd = 5.*np.diff(wc, axis=1)/winch.durations[:, None, None]
            winch_hulls = _subdivide(wc, 5)
            max_rate = _norm_bound(wd)
            if (np.min(winch_hulls) < -1e-8 or np.max(winch_hulls) > kin.delta_max+1e-8 or
                    max_rate > kin.v_max+1e-8):
                continue
            # Bound variation between samples using Bezier derivative bounds.
            # The normalized thrust axis changes at most |jerk|/|thrust|;
            # the heading construction contributes a second normalization.
            jerk = 3.*np.diff(ddp, axis=1)/times[:, None, None]
            max_jerk = _norm_bound(jerk)
            scaled = np.maximum(1., np.max(np.abs(wc))/kin.delta_max)
            powers = scaled**np.arange(len(kin.coefficients))
            tip_bound = np.max(np.linalg.norm(np.sum(np.abs(kin.coefficients)*powers[:, None, None], axis=0), axis=-1))
            slope_powers = scaled**np.arange(len(kin.first))
            slope_bound = np.max(np.linalg.norm(np.sum(np.abs(kin.first)*slope_powers[:, None, None], axis=0), axis=-1))
            min_force = gravity-max_acceleration
            if min_force <= .5 or gravity+max_acceleration > thrust_max:
                continue
            axis_rate = max_jerk/min_force
            # |zb cross heading| >= zb.z, bounded by the acceleration hull.
            vertical = min_force/(gravity+max_acceleration)
            rotation_rate = axis_rate*(2.+2./vertical)
            height_rate = max_speed + tip_bound*rotation_rate + slope_bound*max_rate
            step = .001
            count = int(np.ceil(flight.knots[-1]/step))
            step = flight.knots[-1]/count
            heading = rotz(yaw)[:, 0]
            times_grid = np.linspace(0., flight.knots[-1], count+1)
            body_position, _, body_acceleration = flight.sample_many(times_grid)
            zb = body_acceleration + [0., 0., gravity]
            zb /= np.linalg.norm(zb, axis=-1, keepdims=True)
            yb = np.cross(zb, heading)
            yb /= np.linalg.norm(yb, axis=-1, keepdims=True)
            row = np.stack((np.cross(yb, zb)[:, 2], yb[:, 2], zb[:, 2]), axis=-1)
            travel, _, _ = winch.sample_many(times_grid)
            tips = kin.tip_positions_body(travel[:, 0])
            heights = body_position[:, 2, None] + (tips @ row[..., None])[..., 0]
            if np.all(heights >= table_height+.008+height_rate*step/2.):
                transfer, transfer_corridors, transfer_winch = flight, cells, winch
                loaded_start, mode = pickup.firm_time, 'joint'
                break
        if mode == 'fallback':
            if loaded_departure_forward > 0.:
                raise ValueError('No certified nonreversing loaded departure trajectory')
            transfer, transfer_corridors, transfer_winch = fallback_transfer
    return GraspMission(pickup, transfer, transfer_corridors, approach, corridors,
                        (perf_counter()-started)*1000., preload_force, payload_mass, grip_friction,
                        transfer_winch, loaded_start, mode,
                        yaw_flight(approach) if approach is not None else None)
