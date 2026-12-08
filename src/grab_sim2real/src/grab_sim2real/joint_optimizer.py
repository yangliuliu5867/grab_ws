"""Five-state minimum-jerk planning for position, spool travel and heading."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from time import perf_counter

import numpy as np

from scipy.optimize import brentq, minimize

from .capture_dynamics import CaptureDynamics, MAX_PAYLOAD_MASS_KG
from .se3_envelope import SIGNS, BARE_ENVELOPE
from .minco import _basis, _minco, _sample, _GAUSS_U, _GAUSS_W, _EXACT_JERK_BASIS
from .planning import JointPlan, rotz
from .safe_corridor import _bezier, _norm_bound, _POWER_TO_BEZIER, _split
from .winch_kinematics import default_kinematics


@lru_cache(maxsize=16)
def _quadrature(count):
    u = np.linspace(0., 1., count)
    w = np.full(count, 1. / (count - 1))
    w[[0, -1]] *= .5
    return u, w, np.stack([_basis(u, r) for r in range(4)])


@lru_cache(maxsize=1)
def _velocity_hull_mapping():
    mapping = np.eye(5)[None]
    for _ in range(3):
        mapping = np.array([half for segment in mapping for half in _split(segment)])
    return mapping.reshape(-1, 5) @ (5.*np.diff(_POWER_TO_BEZIER, axis=0))


class _Trajectory:
    def __init__(self, coefficients, durations):
        self.knots = np.r_[0., np.cumsum(durations)]
        self.durations = durations
        self.coefficients = coefficients

    def __call__(self, t):
        t = float(np.clip(t, 0., self.knots[-1]))
        segment = min(3, np.searchsorted(self.knots[1:], t, side='right'))
        duration = self.durations[segment]
        u = (t - self.knots[segment]) / duration
        return _sample(self.coefficients[segment], u, duration)


@dataclass
class JointOptPlan(JointPlan):
    curve: _Trajectory | None = None
    firm_time: float = 0.
    open_delta: float = 0.
    warm_start_params: np.ndarray | None = None
    solve_time_ms: float = 0.
    converged: bool = False
    constraint_violations: dict | None = None
    grip_compression: float = .008
    capture_dynamics: CaptureDynamics | None = None

    def sample(self, t):
        if self.curve is None or self.curve.coefficients.shape[-1] < 5:
            return super().sample(t)
        p, v, a = self.curve(t)
        return p[:3], v[:3], a[:3], float(p[4]), float(v[4])

    def execution_sample(self, t, *, lift_allowed):
        if not lift_allowed and t >= self.firm_time:
            position, _, _, yaw, _ = self.sample(self.firm_time)
            return position, np.zeros(3), np.zeros(3), yaw, 0.
        return self.sample(t)

    def sample_winch(self, t):
        position, velocity, _ = self.curve(t)
        return float(position[3]), float(velocity[3])


def _normalize(vector, derivative):
    norm = np.sqrt(np.einsum('...i,...i->...', vector, vector) + 1e-16)
    unit = vector / norm[..., None]
    dnorm = np.einsum('...i,...ip->...p', unit, derivative)
    dunit = (derivative - unit[..., None] * dnorm[..., None, :]) / norm[..., None, None]
    return unit, dunit, norm, dnorm


def _cross(a, da, b, db):
    return (np.cross(a, b), np.cross(da, b[..., None], axisa=-2, axisb=-2, axisc=-2)
            + np.cross(a[..., None], db, axisa=-2, axisb=-2, axisc=-2))


def _dot(a, da, b, db):
    return (np.einsum('...i,...i->...', a, b),
            np.einsum('...ip,...i->...p', da, b) + np.einsum('...i,...ip->...p', a, db))


def _unit_rate(unit, dunit, norm, dnorm, rate, drate):
    radial, dradial = _dot(unit, dunit, rate, drate)
    value = (rate - unit * radial[..., None]) / norm[..., None]
    derivative = (drate - dunit * radial[..., None, None]
                  - unit[..., None] * dradial[..., None, :]
                  - value[..., None] * dnorm[..., None, :]) / norm[..., None, None]
    return value, derivative


class _Problem:
    def __init__(self, start, velocity, acceleration, center, yaw, size, table_height,
                 grasp_speed, payload_mass, vehicle_mass, delta, delta_dot, initial_yaw,
                 kinematics, samples, gravity, lift_forward=None, lift_exit_speed=0., grip_compression=.008,
                 entry_gap_margin=.008, tip_depth=0., approach_speed_limit=2., lift_min_forward_speed=0.,
                 lift_exit_velocity=None, firm_min_forward_speed=0., lift_height=.28,
                 grip_friction=1.1, grip_stiffness=300., corridor_halfspaces=None,
                 obstacle_vertices=None, obstacle_axes=None, collision_envelope=None,
                 yaw_rate_limit=1.5, initial_yaw_rate=0., initial_yaw_acceleration=0.):
        self.corridor_halfspaces = corridor_halfspaces
        self.obstacle_vertices = obstacle_vertices
        self.obstacle_axes = obstacle_axes
        self.collision_envelope = BARE_ENVELOPE if collision_envelope is None else collision_envelope
        self.kinematics = kinematics
        self.center = center
        self.axis, self.side = rotz(yaw)[:, :2].T
        self.speed, self.gravity = grasp_speed, gravity
        self.approach_speed_limit = approach_speed_limit
        self.lift_min_forward_speed = lift_min_forward_speed
        self.firm_min_forward_speed = max(firm_min_forward_speed, lift_min_forward_speed)
        self.carry_risk = np.clip((payload_mass-.18)/.10, 0., 1.)*np.clip(grasp_speed/.8, 0., 1.)
        self.table = table_height + .008
        self.contact_center = center - [0., 0., min(tip_depth, max(0., size[2]-.015))]
        self.width = 2. * size[1]
        self.thrust_limit = np.array([15., 15., 15.-self.carry_risk*payload_mass*gravity/vehicle_mass,
                                      15.-payload_mass*gravity/vehicle_mass])
        # Place moderate-speed contact deeper along the target so the jaws
        # can close across both sides before the vehicle starts braking.
        entry_fraction = np.interp(grasp_speed, [.03, .50, 1.], [.40, .15, .40])
        self.contact_axial_offset = -entry_fraction*size[0] * min(grasp_speed/.5, 1.)
        self.clamp_duration = np.interp(grasp_speed, [.03, .50, 1.], [.50, .70, .68])
        # At high speed the window for developing a firm grip is shorter.
        self.firm_gap_weight = np.interp(grasp_speed, [.50, 1.], [8.e7, 3.e8])
        self.contact_speed_tolerance = np.interp(grasp_speed, [.50, 1.], [.015, .006])
        self.yaw_rate_limit = yaw_rate_limit
        self.initial_yaw_rate = initial_yaw_rate
        self.initial_yaw_acceleration = initial_yaw_acceleration
        self.parameter_count = 19
        self.yaw = yaw
        self.initial_yaw = initial_yaw
        self.yaw_delta = 0. if initial_yaw is None else np.arctan2(np.sin(yaw-initial_yaw), np.cos(yaw-initial_yaw))
        # Reserve extra space for a moving approach that starts off-center.
        # Close faster after entry so the extra clearance does not delay capture.
        entry_yaw = yaw if initial_yaw is None else initial_yaw
        tip_start = start + rotz(entry_yaw) @ kinematics.tip_center_body(delta)
        lateral_offset = abs(self.side @ (tip_start-center))
        self.alignment = np.clip((lateral_offset-.002)/.004, 0., 1.) * np.clip(
            (grasp_speed-.20)/.20, 0., 1.)
        self.open_clearance = entry_gap_margin + .002*self.alignment
        self.entry_clearance = entry_gap_margin + .002 + .002*self.alignment
        max_delta = kinematics.delta_max
        available_compression = self.width - kinematics.gap_width(max_delta)
        if available_compression <= 0. or kinematics.gap_width(0.) < self.width + self.open_clearance:
            raise ValueError('Box width is outside the calibrated opening and closing range')
        # Keep a fifth of the available closure in reserve for loaded motion.
        self.grip_compression = min(grip_compression, .8*available_compression)
        self.capture = CaptureDynamics(payload_mass, grasp_speed, grip_friction, grip_stiffness, gravity)
        # Tendon compliance must develop the friction-cone force before departure.
        required_compression = self.capture.force/grip_stiffness
        self.grip_compression = min(.8*available_compression, max(self.grip_compression, required_compression))
        gap_target = self.width - self.grip_compression
        self.open_delta = brentq(lambda travel: kinematics.gap_width(travel) - self.width - self.open_clearance,
                                 0., max_delta)
        closed = brentq(lambda travel: kinematics.gap_width(travel) - gap_target, 0., max_delta)
        self.capture_compression = min(.003, .5*self.grip_compression)
        capture_delta = brentq(lambda travel: kinematics.gap_width(travel)
                               - self.width + self.capture_compression, 0., max_delta)
        self.capture_time = max((capture_delta-self.open_delta)/(.75*kinematics.v_max),
                                .5*size[0]/max(grasp_speed, .03))
        self.clamp_duration = max(self.clamp_duration,
                                  self.capture.dwell(closed-self.open_delta, kinematics.v_max))
        self.capture_axial_limit = .5*size[0]
        self.start = np.r_[start, delta, yaw-self.yaw_delta]
        self.start_derivatives = np.array([np.r_[velocity, delta_dot, initial_yaw_rate], np.r_[acceleration, 0., initial_yaw_acceleration]])
        self.finish_derivatives = np.zeros((2, 5))
        self.finish_derivatives[0, :3] = lift_exit_speed*self.axis
        if lift_exit_velocity is not None:
            self.finish_derivatives[0, :3] = lift_exit_velocity
        open_body = self.contact_center - rotz(yaw) @ kinematics.tip_center_body(0.)
        closed_body = self.contact_center - rotz(yaw) @ kinematics.tip_center_body(closed)
        forward = .30 + .20*grasp_speed if lift_forward is None else lift_forward
        self.finish = np.r_[closed_body + forward*self.axis + [0., 0., lift_height], closed, yaw]
        duration = np.linalg.norm(start - open_body)
        entry_distance = np.clip(.20 * grasp_speed + .07, .12, .33)
        self.seed = np.r_[
            open_body - entry_distance*self.axis, .015,
            self.contact_center + self.contact_axial_offset*self.axis
            - rotz(yaw) @ kinematics.tip_center_body(.94*self.open_delta), .94*self.open_delta,
            closed_body + (.035 + .24*grasp_speed)*self.axis + [0., 0., .08*self.carry_risk], closed,
            np.log([max(.6, duration / .65), max(.32, .55 - .16*grasp_speed),
                    max(.65, 1.35*closed / kinematics.v_max), 1.45])]
        self.seed = np.r_[self.seed, [yaw-.25*self.yaw_delta, yaw, yaw]]
        self.samples = max(samples, 49)

    def coefficients(self, params, differentiate=False):
        # XYZ and spool retain the legacy 16-parameter layout. Three yaw knot
        # values extend that layout; all five channels share optimized times.
        duration = np.exp(params[12:16])
        points = np.vstack([self.start[:4], params[:12].reshape(3, 4), self.finish[:4]])
        spatial = _minco(points, duration, self.start_derivatives[:, :4],
                         self.finish_derivatives[:, :4], differentiate)
        headings = np.r_[self.start[4], params[16:19], self.finish[4]][:, None]
        heading = _minco(headings, duration, self.start_derivatives[:, 4:],
                         self.finish_derivatives[:, 4:], differentiate, fixed_velocity_knots=(2,), fixed_acceleration_knots=(2,))
        if not differentiate:
            return np.concatenate((spatial, heading), axis=-1)
        coefficients, derivative = spatial
        yaw_coefficients, yaw_derivative = heading
        dc = np.zeros((4, 6, 5, self.parameter_count))
        dc[:, :, :4, :16] = derivative
        dc[:, :, 4:5, 16:19] = yaw_derivative[:, :, :, :3]
        dc[:, :, 4:5, 12:16] = yaw_derivative[:, :, :, 3:]
        return np.concatenate((coefficients, yaw_coefficients), axis=-1), dc

    def winch_constraints(self, params):
        """Physical travel/rate margins at every polynomial extremum and endpoint."""
        duration = np.exp(params[12:16])
        coefficients, dc = self.coefficients(params, True)
        margins, derivatives = [], []
        for segment in range(4):
            for order, limit in ((0, self.kinematics.delta_max), (1, self.kinematics.v_max)):
                polynomial = np.polynomial.polynomial.polyder(coefficients[segment, :, 3], m=order+1)
                roots = np.polynomial.polynomial.polyroots(polynomial)
                interior = roots.real[(np.abs(roots.imag) < 1.e-9) & (roots.real > 0.) & (roots.real < 1.)]
                basis = _basis(np.r_[0., 1., interior], order)/duration[segment]**order
                values = basis @ coefficients[segment, :, 3]
                derivative = basis @ dc[segment, :, 3, :]
                derivative[:, 12+segment] -= order*values
                # Fixed boundary states have exactly zero parameter sensitivity.
                # Remove elimination roundoff at active zero-travel endpoints.
                if segment == 0:
                    values[0] = self.start[3] if order == 0 else self.start_derivatives[0, 3]
                    derivative[0] = 0.
                if segment == 3:
                    values[1] = self.finish[3] if order == 0 else self.finish_derivatives[0, 3]
                    derivative[1] = 0.
                low, high = np.argmin(values), np.argmax(values)
                margins.extend((values[low]+(limit if order else 0.), limit-values[high]))
                derivatives.extend((derivative[low], -derivative[high]))
        return np.asarray(margins), np.asarray(derivatives)

    def evaluate(self, params, *, violations=False, physical_constraints=False):
        u, weights, basis = _quadrature(max(self.samples, 97) if violations or physical_constraints else self.samples)
        duration = np.exp(params[12:16])
        coefficients, dc = self.coefficients(params, True)
        scale = duration[None, :, None, None]**-np.arange(4)[:, None, None, None]
        values = np.einsum('rki,sid->rskd', basis, coefficients) * scale
        deriv = np.einsum('rki,sidp->rskdp', basis, dc) * scale[..., None]
        for segment in range(4):
            deriv[:, segment, :, :, 12 + segment] -= values[:, segment] * np.arange(4)[:, None, None]
        position, velocity, acceleration, jerk = values[..., :3]
        dp, dv, da, dj = deriv[..., :3, :]
        delta, delta_dot = values[:2, ..., 3]
        dd, ddot = deriv[:2, ..., 3, :]
        force = acceleration + [0., 0., self.gravity]
        zb, dzb, thrust, dthrust = _normalize(force, da)

        yaw, yaw_rate = values[:2, ..., 4]
        dyaw, dyaw_rate = deriv[:2, ..., 4, :]
        xc = np.stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)], axis=-1)
        side_heading = np.stack([-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)], axis=-1)
        dxc = side_heading[..., None]*dyaw[..., None, :]
        lateral, dlateral = _cross(zb, dzb, xc, dxc)
        yb, dyb, lateral_norm, dlateral_norm = _normalize(lateral, dlateral)
        xb, dxb = _cross(yb, dyb, zb, dzb)

        tips = self.kinematics.tip_positions_body(delta)
        slopes = self.kinematics.dtip_ddelta(delta)
        tip_gradient = slopes[..., None] * dd[..., None, None, :]
        z_row = np.stack([xb[..., 2], yb[..., 2], zb[..., 2]], axis=-1)
        dz_row = np.stack([dxb[..., 2, :], dyb[..., 2, :], dzb[..., 2, :]], axis=-2)
        height, dheight = _dot(z_row[..., None, :], dz_row[..., None, :, :], tips, tip_gradient)
        height += position[..., 2, None]
        dheight += dp[..., 2, None, :]
        rotation_all = np.stack((xb, yb, zb), axis=-1)
        drotation_all = np.stack((dxb, dyb, dzb), axis=-2)
        below, above = np.asarray(self.collision_envelope)
        body_vertices = (above-below)/2. + SIGNS*(above+below)/2.
        world_vertices = position[..., None, :] + np.einsum('skij,vj->skvi', rotation_all, body_vertices)
        dvertices = dp[..., None, :, :] + np.einsum('skijp,vj->skvip', drotation_all, body_vertices)
        safety, dsafety = [], []
        if self.corridor_halfspaces is not None:
            for segment, planes in enumerate(self.corridor_halfspaces):
                normals, offsets = planes[:, :3], planes[:, 3]
                projection = np.einsum('kvi,ni->kvn', world_vertices[segment], normals)
                active = projection.argmax(axis=1)
                support = projection.max(axis=1)
                derivative = np.einsum('kvip,ni->kvnp', dvertices[segment], normals)
                selected = np.take_along_axis(derivative, active[:, None, :, None], axis=1)[:, 0]
                safety.append((offsets-support).ravel())
                dsafety.append(-selected.reshape(-1, self.parameter_count))
        if self.obstacle_vertices is not None and len(self.obstacle_vertices):
            fixed = np.broadcast_to(self.obstacle_axes, rotation_all.shape)
            axes = np.concatenate((fixed, rotation_all), axis=-1)
            daxes = np.concatenate((np.zeros_like(drotation_all), drotation_all), axis=-2)
            projection = np.einsum('skvi,skin->skvn', world_vertices, axes)
            dprojection = (np.einsum('skvip,skin->skvnp', dvertices, axes)
                           + np.einsum('skvi,skinp->skvnp', world_vertices, daxes))
            def extreme(value, derivative, maximum):
                index = value.argmax(axis=-2) if maximum else value.argmin(axis=-2)
                return (np.take_along_axis(value, index[..., None, :], axis=-2)[..., 0, :],
                        np.take_along_axis(derivative, index[..., None, :, None], axis=-3)[..., 0, :, :])
            lo, dlo = extreme(projection, dprojection, False)
            hi, dhi = extreme(projection, dprojection, True)
            for vertices in self.obstacle_vertices:
                other = np.einsum('vi,skin->skvn', vertices, axes)
                dother = np.einsum('vi,skinp->skvnp', vertices, daxes)
                olo, dolo = extreme(other, dother, False)
                ohi, dohi = extreme(other, dother, True)
                gaps = np.concatenate((lo-ohi, olo-hi), axis=-1)
                dgaps = np.concatenate((dlo-dohi, dolo-dhi), axis=-2)
                active = gaps.argmax(axis=-1)
                gap = np.take_along_axis(gaps, active[..., None], axis=-1)[..., 0]
                dgap_obstacle = np.take_along_axis(dgaps, active[..., None, None], axis=-2)[..., 0, :]
                safety.append((gap-.005).ravel())
                dsafety.append(dgap_obstacle.reshape(-1, self.parameter_count))
        safety = np.concatenate(safety) if safety else np.empty(0)
        dsafety = np.concatenate(dsafety) if dsafety else np.empty((0, self.parameter_count))
        if physical_constraints:
            mapping = _velocity_hull_mapping()
            speed_hull = np.einsum('ki,sid->skd', mapping, coefficients[:2, :, :3])/duration[:2, None, None]
            dspeed_hull = np.einsum('ki,sidp->skdp', mapping, dc[:2, :, :3, :])/duration[:2, None, None, None]
            for segment in range(2):
                dspeed_hull[segment, :, :, 12+segment] -= speed_hull[segment]
            norm = np.linalg.norm(speed_hull, axis=-1)
            dnorm = np.einsum('ski,skip->skp', speed_hull, dspeed_hull)/np.maximum(norm, 1.e-12)[..., None]
            yaw_hull = np.einsum('ki,si->sk', mapping, coefficients[:, :, 4])/duration[:, None]
            dyaw_hull = np.einsum('ki,sip->skp', mapping, dc[:, :, 4, :])/duration[:, None, None]
            for segment in range(4):
                dyaw_hull[segment, :, 12+segment] -= yaw_hull[segment]
            yaw_margins = np.r_[(self.yaw_rate_limit-yaw_hull).ravel(),
                                (self.yaw_rate_limit+yaw_hull).ravel()]
            yaw_derivatives = np.vstack((-dyaw_hull.reshape(-1, self.parameter_count),
                                          dyaw_hull.reshape(-1, self.parameter_count)))
            approach_gap = self.kinematics.gap_width(delta[:2])-self.width-self.open_clearance
            dapproach_gap = self.kinematics.dgap_ddelta(delta[:2])[..., None]*dd[:2]
            margins = np.concatenate(((height-self.table).ravel(), (thrust-.5).ravel(),
                                      (self.thrust_limit[:, None]-thrust).ravel(),
                                      (self.approach_speed_limit-norm).ravel(), approach_gap.ravel(),
                                      [min(self.kinematics.delta_max-.001, self.finish[3])-delta[2, -1],
                                       velocity[2, -1] @ self.axis-self.firm_min_forward_speed,
                                       delta_dot[2, -1]]))
            derivatives = np.concatenate((dheight.reshape(-1, self.parameter_count), dthrust.reshape(-1, self.parameter_count),
                                          -dthrust.reshape(-1, self.parameter_count), -dnorm.reshape(-1, self.parameter_count),
                                          dapproach_gap.reshape(-1, self.parameter_count), -dd[2, -1][None],
                                          (self.axis @ dv[2, -1])[None], ddot[2, -1][None]))
            return np.r_[margins, safety, yaw_margins], np.vstack((derivatives, dsafety, yaw_derivatives))
        gap = self.kinematics.gap_width(delta)
        dgap = self.kinematics.dgap_ddelta(delta)[..., None] * dd

        seg = 2
        z_rate, dz_rate = _unit_rate(zb[seg], dzb[seg], thrust[seg], dthrust[seg], jerk[seg], dj[seg])
        lat_rate, dlat_rate = _cross(z_rate, dz_rate, xc[seg], dxc[seg])
        heading_rate = side_heading[seg]*yaw_rate[seg, :, None]
        dheading_rate = (side_heading[seg, :, :, None]*dyaw_rate[seg, :, None, :]
                         - xc[seg, :, :, None]*yaw_rate[seg, :, None, None]*dyaw[seg, :, None, :])
        added_rate, dadded_rate = _cross(zb[seg], dzb[seg], heading_rate, dheading_rate)
        lat_rate += added_rate
        dlat_rate += dadded_rate
        y_rate, dy_rate = _unit_rate(yb[seg], dyb[seg], lateral_norm[seg], dlateral_norm[seg], lat_rate, dlat_rate)
        cross1, dcross1 = _cross(y_rate, dy_rate, zb[seg], dzb[seg])
        cross2, dcross2 = _cross(yb[seg], dyb[seg], z_rate, dz_rate)
        row_rate = np.stack([(cross1 + cross2)[..., 2], y_rate[..., 2], z_rate[..., 2]], axis=-1)
        drow_rate = np.stack([(dcross1 + dcross2)[..., 2, :], dy_rate[..., 2, :],
                              dz_rate[..., 2, :]], axis=-2)
        rod_center = tips[seg].mean(axis=-2)
        center_slope = slopes[seg].mean(axis=-2)
        curvature = self.kinematics.d2tip_ddelta2(delta[seg]).mean(axis=-2)
        body_rate = center_slope * delta_dot[seg, :, None]
        dbody_rate = (center_slope[..., None] * ddot[seg, :, None, :]
                      + (curvature * delta_dot[seg, :, None])[..., None] * dd[seg, :, None, :])
        rotational, drotational = _dot(row_rate, drow_rate, rod_center, tip_gradient[seg].mean(axis=-3))
        retraction, dretraction = _dot(z_row[seg], dz_row[seg], body_rate, dbody_rate)
        tip_vz = velocity[seg, :, 2] + rotational + retraction
        dtip_vz = dv[seg, :, 2] + drotational + dretraction

        # The full world rod-center estimate is needed only for the axial corridor.
        center_body = tips[1].mean(axis=-2)
        dcenter_body = tip_gradient[1].mean(axis=-3)
        rotation = np.stack([xb[1], yb[1], zb[1]], axis=-1)
        drotation = np.stack([dxb[1], dyb[1], dzb[1]], axis=-2)
        displacement = position[1] - self.contact_center + np.einsum('kij,kj->ki', rotation, center_body)
        ddisplacement = (dp[1] + np.einsum('kijp,kj->kip', drotation, center_body)
                         + np.einsum('kij,kjp->kip', rotation, dcenter_body))
        axial = displacement @ self.axis
        daxial = np.einsum('kip,i->kp', ddisplacement, self.axis)
        sideways = displacement @ self.side
        dsideways = np.einsum('kip,i->kp', ddisplacement, self.side)
        contact_v = velocity[2, 0] - self.speed*self.axis
        clamp_rotation = np.stack([xb[seg], yb[seg], zb[seg]], axis=-1)
        dclamp_rotation = np.stack([dxb[seg], dyb[seg], dzb[seg]], axis=-2)
        clamp_displacement = position[seg]-self.contact_center + np.einsum('kij,kj->ki', clamp_rotation, rod_center)
        dclamp_displacement = (dp[seg] + np.einsum('kijp,kj->kip', dclamp_rotation, rod_center)
                               + np.einsum('kij,kjp->kip', clamp_rotation, tip_gradient[seg].mean(axis=-3)))
        clamp_axial = clamp_displacement @ self.axis
        dclamp_axial = np.einsum('kip,i->kp', dclamp_displacement, self.axis)

        # Three Gauss nodes integrate the squared quadratic jerk exactly.
        exact = np.einsum('ki,sid->skd', _EXACT_JERK_BASIS, coefficients) / duration[:, None, None]**3
        dexact = np.einsum('ki,sidp->skdp', _EXACT_JERK_BASIS, dc) / duration[:, None, None, None]**3
        for s in range(4):
            dexact[s, :, :, 12 + s] -= 3.*exact[s]
        weighted_jerk = exact * [1., 1., 1., .15, .03]
        segment_energy = .5*np.einsum('k,skd,skd->s', _GAUSS_W, weighted_jerk, exact)
        cost = duration @ (segment_energy + 5.)
        gradient = np.einsum('s,k,skd,skdp->p', duration, _GAUSS_W, weighted_jerk, dexact)
        gradient[12:16] += duration * (segment_energy + 5.)
        report = {}

        def penalty(name, margin, derivative, weight, segments=None):
            nonlocal cost, gradient
            positive = np.maximum(margin, 0.)
            if violations:
                report[name] = float(np.max(positive))
            if segments is None:
                cost += weight * np.sum(positive**3)
                gradient += 3.*weight * (positive.ravel()**2 @ derivative.reshape(-1, self.parameter_count))
                return
            quadrature = duration[segments, None] * weights
            quadrature = quadrature.reshape(quadrature.shape + (1,)*(positive.ndim-2))
            integral = quadrature * positive**3
            cost += weight * np.sum(integral)
            gradient += 3.*weight * ((quadrature * positive**2).ravel() @ derivative.reshape(-1, self.parameter_count))
            gradient[12 + np.arange(4)[segments]] += weight * integral.reshape(len(integral), -1).sum(axis=1)

        penalty('yaw_rate_rad_s', np.abs(yaw_rate)-self.yaw_rate_limit,
                np.sign(yaw_rate)[..., None]*dyaw_rate, 2.e5, slice(None))
        if len(safety):
            penalty('coupled_clearance_m', -safety, -dsafety, 3.e9)
        all_segments = slice(None)
        approach = slice(0, 2)
        clamp = slice(2, 3)
        penalty('table_clearance_m', self.table - height, -dheight, 2.e8, all_segments)
        penalty('approach_gap_m', self.width + self.open_clearance - gap[:2], -dgap[:2], 2.e7, approach)
        # Widen the corridor with distance ahead of the box, and stop at the contact plane.
        penalty('entry_corridor_m', np.abs(sideways) - .018 + .20*axial,
                np.sign(sideways)[:, None]*dsideways + .20*daxial, 2.e6)
        contact_position = displacement[-1] - self.contact_axial_offset*self.axis
        penalty('contact_position_m', np.abs(contact_position) - [.006, .010, .010],
                np.sign(contact_position[:, None])*ddisplacement[-1], 5.e7)
        penalty('entry_gap_at_contact_m', gap[1, -1] - self.width - self.entry_clearance,
                 dgap[1, -1], 8.e7)
        # Prevent the rods from leaving the rear face before effective squeeze.
        compression = np.maximum(self.width-gap[seg], 0.)
        axial_allowance = self.capture_axial_limit + 12.*compression
        daxial_allowance = -12.*(gap[seg] < self.width)[:, None]*dgap[seg]
        penalty('capture_axial_m', (clamp_axial-axial_allowance)[None],
                (dclamp_axial-daxial_allowance)[None], 3.e9, clamp)
        progress = np.minimum(u*duration[seg]/self.capture_time, 1.)
        capture_gap = self.width+self.open_clearance - progress*(self.open_clearance+self.capture_compression)
        dcapture_gap = np.zeros((len(u), self.parameter_count))
        dcapture_gap[:, 14] = -(self.open_clearance+self.capture_compression)*np.where(progress < 1., progress, 0.)
        penalty('capture_gap_m', (gap[seg]-capture_gap)[None],
                (dgap[seg]-dcapture_gap)[None], 3.e9, clamp)
        if self.alignment:
            side_row = np.stack([xb[seg] @ self.side, yb[seg] @ self.side, zb[seg] @ self.side], axis=-1)
            dside_row = np.stack([np.einsum('kip,i->kp', dcolumn[seg], self.side)
                                  for dcolumn in (dxb, dyb, dzb)], axis=-2)
            lateral, dlateral = _dot(side_row, dside_row, rod_center, tip_gradient[seg].mean(axis=-3))
            lateral += (position[seg] - self.center) @ self.side
            dlateral += np.einsum('kip,i->kp', dp[seg], self.side)
            penalty('clamp_lateral_m', np.abs(lateral)[None],
                    (np.sign(lateral)[:, None]*dlateral)[None], 3.e7*self.alignment, clamp)
            penalty('contact_closing_speed_m_s', .14-delta_dot[seg, 0],
                    -ddot[seg, 0], 2.e5*self.alignment)
        # After capture, lift the clamped object instead of dragging it while braking.
        lift_progress = np.clip((u*duration[2]-self.capture_time)/.35, 0., 1.)
        lift_target = .08*self.carry_risk*lift_progress**2
        dlift = np.zeros((len(u), self.parameter_count))
        dlift[:, 14] = .16*self.carry_risk*lift_progress*np.where(
            (lift_progress > 0.) & (lift_progress < 1.), u*duration[2]/.35, 0.)
        center_height = height[clamp].mean(axis=-1) - self.contact_center[2]-lift_target
        penalty('clamp_height_m', np.abs(center_height) - .012,
                np.sign(center_height)[..., None]*(dheight[clamp].mean(axis=-2)-dlift), 2.e7, clamp)
        penalty('clamp_vertical_speed_m_s', np.abs(tip_vz[None]) - (.075+.4*self.carry_risk),
                np.sign(tip_vz)[None, :, None]*dtip_vz[None], 1.2e5, clamp)
        penalty('firm_gap_m', gap[2, -1] - self.width + (self.grip_compression-.001), dgap[2, -1], self.firm_gap_weight)
        clamp_time_gradient = np.zeros(self.parameter_count)
        clamp_time_gradient[14] = -duration[2]
        penalty('clamp_duration_s', self.clamp_duration-duration[2], clamp_time_gradient, 2.e3)
        penalty('contact_speed_m_s', np.abs(contact_v) - self.contact_speed_tolerance,
                np.sign(contact_v)[:, None]*dv[2, 0], 1.e6)
        penalty('contact_tilt', np.cos(np.deg2rad(32.)) - zb[clamp, :, 2],
                -dzb[clamp, :, 2], 5.e4, clamp)
        penalty('minimum_thrust_m_s2', .5-thrust, -dthrust, 2.e4, all_segments)
        penalty('maximum_thrust_m_s2', thrust-self.thrust_limit[:, None], dthrust, 2.e4, all_segments)
        penalty('winch_travel_m', np.stack([-delta, delta-self.kinematics.delta_max], axis=-1),
                np.stack([-dd, dd], axis=-2), 4.e8, all_segments)
        penalty('winch_speed_m_s', np.abs(delta_dot)-self.kinematics.v_max,
                np.sign(delta_dot)[..., None]*ddot, 3.e8, all_segments)
        penalty('approach_pitch', -xb[:2, :, 2]-np.sin(np.deg2rad(25.)),
                -dxb[:2, :, 2], 4.e4, approach)
        speed = np.maximum(np.linalg.norm(velocity[:2], axis=-1), 1.e-9)
        speed_gradient = np.einsum('ski,skip->skp', velocity[:2], dv[:2])/speed[..., None]
        penalty('approach_speed_m_s', speed - self.approach_speed_limit, speed_gradient, 2.e5, approach)
        forward_speed = (velocity[3] @ self.axis)[None]
        penalty('retreat_reverse_speed_m_s', self.lift_min_forward_speed-forward_speed-.005,
                -np.einsum('kip,i->kp', dv[3], self.axis)[None], 5.e5, slice(3, 4))
        return (cost, gradient, report) if violations else (cost, gradient)


def optimize_joint_grasp(start_position, start_velocity, box_center, box_yaw, *,
                         box_half_size=(.04, .04, .04), table_height=0., grasp_speed=.03,
                         start_acceleration=(0., 0., 0.), delta0=0., delta_dot0=0.,
                         initial_yaw=None, payload_mass=.15, vehicle_mass=1.875,
                         gravity=9.8015, kinematics=None, samples=12, warm_start_params=None,
                          max_iterations=None, lift_forward=None, lift_exit_speed=0.,
                          grip_compression=.008, entry_gap_margin=.008, tip_depth=0., approach_speed_limit=2.,
                            lift_min_forward_speed=0., lift_exit_velocity=None, firm_min_forward_speed=0.,
                          lift_height=.28, grip_friction=1.1, grip_stiffness=300.,
                          corridor_halfspaces=None, obstacles=None, collision_envelope=None,
                          yaw_rate_limit=1.5, initial_yaw_rate=0., initial_yaw_acceleration=0.):
    """Return a sampled reference, with SI-unit residuals for its soft constraints."""
    started = perf_counter()
    start, velocity, center, size, acceleration = [
        np.asarray(value, dtype=float).reshape(3) for value in
        (start_position, start_velocity, box_center, box_half_size, start_acceleration)]
    kin = default_kinematics() if kinematics is None else kinematics
    if (not np.all(np.isfinite(np.r_[start, velocity, center, size, acceleration, box_yaw,
                                    table_height, grasp_speed, payload_mass, vehicle_mass,
                                     gravity, delta0, delta_dot0, yaw_rate_limit, initial_yaw_rate, initial_yaw_acceleration, 0. if initial_yaw is None else initial_yaw]))
            or yaw_rate_limit <= 0. or abs(initial_yaw_rate) > yaw_rate_limit
            or min(size) <= 0. or samples < 12 or not 0. <= grasp_speed <= 2.
            or not np.isfinite(approach_speed_limit) or approach_speed_limit <= 0.
            or grasp_speed > approach_speed_limit or np.linalg.norm(velocity) > approach_speed_limit
            or not 0. <= delta0 <= kin.delta_max or abs(delta_dot0) > kin.v_max
            or not 0. <= lift_exit_speed <= .8
            or not 0. <= lift_min_forward_speed <= lift_exit_speed
            or not 0. <= firm_min_forward_speed <= .8
            or not .002 <= grip_compression <= .015
            or not .10 <= lift_height <= 1.0
            or not 0. < entry_gap_margin <= .08
            or not 0. <= tip_depth <= .05
            or (lift_forward is not None and not 0. <= lift_forward < 3.)
            or vehicle_mass <= 0. or not 0. <= payload_mass <= MAX_PAYLOAD_MASS_KG or gravity <= 0. or (max_iterations is not None and max_iterations < 1)):
        raise ValueError('Invalid joint planning state or limits')
    # Use the box's forward and lateral axes for the contact tolerances and
    # optimizer scaling. An equivalent world yaw then yields the same local plan.
    frame = rotz(box_yaw)
    origin = np.array([center[0], center[1], 0.])
    local_exit_velocity = None
    if lift_exit_velocity is not None:
        exit_velocity = np.asarray(lift_exit_velocity, dtype=float)
        if (exit_velocity.shape != (3,) or not np.isfinite(exit_velocity).all()
                or np.linalg.norm(exit_velocity) > .8
                or exit_velocity @ frame[:, 0] < lift_min_forward_speed-1.e-9):
            raise ValueError('Invalid loaded departure velocity')
        local_exit_velocity = exit_velocity @ frame
    local_planes = None
    if corridor_halfspaces is not None:
        local_planes = np.asarray(corridor_halfspaces, dtype=float).copy()
        if (local_planes.ndim != 3 or local_planes.shape[0] != 4 or local_planes.shape[2] != 4
                or not np.isfinite(local_planes).all()
                or np.any(np.linalg.norm(local_planes[..., :3], axis=-1) < 1e-9)):
            raise ValueError('Expected four sets of finite halfspaces [nx,ny,nz,b]')
        local_planes[..., 3] -= local_planes[..., :3] @ origin
        local_planes[..., :3] = local_planes[..., :3] @ frame
    local_obstacles = None
    if obstacles is not None:
        boxes = np.asarray(obstacles, dtype=float)
        if (boxes.shape != (0, 2, 3) and (boxes.ndim != 3 or boxes.shape[1:] != (2, 3)
                or not np.isfinite(boxes).all() or np.any(boxes[:, 0] >= boxes[:, 1]))):
            raise ValueError('Expected finite obstacle boxes')
        corners = boxes[:, :1]+(SIGNS[None]+1.)/2.*(boxes[:, 1:]-boxes[:, :1])
        local_obstacles = (corners-origin) @ frame
    if collision_envelope is not None:
        collision_envelope = np.asarray(collision_envelope, dtype=float)
        if collision_envelope.shape != (2, 3) or not np.isfinite(collision_envelope).all() or np.any(collision_envelope <= 0.):
            raise ValueError('Invalid collision envelope')
    local_yaw = None if initial_yaw is None else initial_yaw-box_yaw
    # Canonicalize sub-picometer rotation roundoff before the active-set solve.
    local_start, local_velocity, local_acceleration = [np.round(value, 14) for value in
                                                     ((start-origin) @ frame, velocity @ frame, acceleration @ frame)]
    problem = _Problem(local_start, local_velocity, local_acceleration,
                       center-origin, 0., size, table_height, grasp_speed, payload_mass,
                       vehicle_mass, delta0, delta_dot0, local_yaw, kin, samples, gravity, lift_forward, lift_exit_speed,
                        grip_compression, entry_gap_margin, tip_depth, approach_speed_limit, lift_min_forward_speed,
                          local_exit_velocity, firm_min_forward_speed, lift_height, grip_friction, grip_stiffness,
                        local_planes, local_obstacles, frame.T, collision_envelope,
                        yaw_rate_limit, initial_yaw_rate, initial_yaw_acceleration)
    seed = problem.seed
    # Scaling keeps spatial offsets, spool travel, and log times in comparable units.
    scale = np.r_[np.tile([.15, .04, .04, .035], 3), [.3, .25, .25, .25], [.15]*3]
    guess = np.zeros(19)
    if warm_start_params is not None:
        warm = np.asarray(warm_start_params, dtype=float)
        if warm.shape not in ((16,), (19,)) or not np.all(np.isfinite(warm)):
            raise ValueError('Warm start must contain 16 or 19 finite values')
        local_warm = np.r_[warm, seed[16:]] if len(warm) == 16 else warm.copy()
        if len(warm) == 19:
            local_warm[16:19] = np.arctan2(np.sin(warm[16:19]-box_yaw), np.cos(warm[16:19]-box_yaw))
        local_warm[17:19] = 0.
        local_warm[:12].reshape(3, 4)[:, :3] = (warm[:12].reshape(3, 4)[:, :3]-origin) @ frame
        guess = (np.round(local_warm, 14)-seed)/scale

    def objective(x):
        params = seed + scale*x
        # Reject line-search probes far outside the numerical range of the
        # normalized quintic elimination. Durations are parametrized by exp.
        if np.max(np.abs(params[12:16])) > 4.:
            return 1.e12 * (1. + x @ x), 2.e12*x
        cost, gradient = problem.evaluate(params)
        return cost, gradient*scale

    if max_iterations is None:
        max_iterations = 120 if warm_start_params is None else 30
    bounds = [(None, None)]*16 + [(None, None), ((-seed[17])/scale[17], (-seed[17])/scale[17]),
                                          ((-seed[18])/scale[18], (-seed[18])/scale[18])]
    result = minimize(objective, guess, jac=True, method='L-BFGS-B', bounds=bounds,
                       options=dict(maxiter=max_iterations, ftol=5e-4, gtol=2e-4, maxls=25))
    params = seed + scale*result.x
    margins, _ = problem.winch_constraints(params)
    physical_margins, _ = problem.evaluate(params, physical_constraints=True)
    if min(np.min(margins), np.min(physical_margins)) < -1.e-8:
        # Cubic soft penalties admit small but real winch overshoots. Refine
        # the same minimum-jerk trajectory with continuous-time hard bounds.
        reference = result.x.copy()

        def constrained_objective(x):
            cost, gradient = objective(x)
            offset = x-reference
            return cost/100. + offset @ offset, gradient/100. + 2.*offset

        @lru_cache(maxsize=1)
        def constraint_values(key):
            params = seed + scale*np.asarray(key)
            winch, dwinch = problem.winch_constraints(params)
            physical, dphysical = problem.evaluate(params, physical_constraints=True)
            return np.r_[winch, physical], np.vstack((dwinch, dphysical))*scale

        def constraints(x):
            return constraint_values(tuple(x))[0]

        def constraint_jacobian(x):
            return constraint_values(tuple(x))[1]

        result = minimize(constrained_objective, result.x, jac=True, method='SLSQP',
                          bounds=[(None, None)]*12 + [((-4.-seed[i])/scale[i], (4.-seed[i])/scale[i])
                                                     for i in range(12, 16)] + bounds[16:],
                          constraints=[dict(type='ineq', fun=constraints, jac=constraint_jacobian)],
                          options=dict(maxiter=max(80, max_iterations), ftol=1.e-9))
        params = seed + scale*result.x
    _, _, report = problem.evaluate(params, violations=True)
    margins, _ = problem.winch_constraints(params)
    report['winch_travel_m'] = max(0., -float(np.min(margins.reshape(4, 4)[:, :2])))
    report['winch_speed_m_s'] = max(0., -float(np.min(margins.reshape(4, 4)[:, 2:])))
    durations = np.exp(params[12:16])
    coefficients = problem.coefficients(params)
    coefficients[:, 0, 4] += box_yaw
    coefficients[:, :, :3] = coefficients[:, :, :3] @ frame.T
    coefficients[:, 0, :3] += origin
    approach_control = _bezier(coefficients[:2, :, :3])
    approach_velocity = 5.*np.diff(approach_control, axis=1)/durations[:2, None, None]
    report['approach_speed_m_s'] = max(0., _norm_bound(approach_velocity)-approach_speed_limit)
    heading_control = _bezier(coefficients[:, :, 4:5])
    heading_rate = 5.*np.diff(heading_control, axis=1)/durations[:, None, None]
    report['yaw_rate_rad_s'] = max(0., _norm_bound(heading_rate)-yaw_rate_limit)
    if report['yaw_rate_rad_s'] > 1.e-7:
        raise ValueError('Could not certify the optimized yaw rate limit')
    curve = _Trajectory(coefficients, durations)
    world_params = params.copy()
    world_params[16:19] += box_yaw
    world_params[:12].reshape(3, 4)[:, :3] = params[:12].reshape(3, 4)[:, :3] @ frame.T + origin

    def body(t):
        return tuple(item[:3] for item in curve(t))

    return JointOptPlan(
        trajectory=body, yaw=box_yaw,
        grasp_time=float(curve.knots[2]), end_time=float(curve.knots[-1]), grasp_center=center,
        initial_yaw=initial_yaw, yaw_duration=float(curve.knots[2]), curve=curve,
        firm_time=float(curve.knots[3]), open_delta=problem.open_delta, warm_start_params=world_params,
        solve_time_ms=(perf_counter()-started)*1000., converged=bool(result.success),
        constraint_violations=report, grip_compression=problem.grip_compression,
        capture_dynamics=problem.capture)


def joint_grasp_window(plan, position, velocity, body_rotation, delta, kinematics, *, contact_speed=0.):
    """Gate the planned clamp on the measured position and approach direction."""
    target_rotation = rotz(plan.yaw)
    tip = position + body_rotation @ kinematics.tip_center_body(delta)
    local = target_rotation.T @ (tip - plan.grasp_center)
    local_velocity = target_rotation.T @ velocity
    return (-.09 <= local[0] <= .045 and abs(local[1]) < .055 and abs(local[2]) < .045
            and -.025 <= local_velocity[0] <= max(1.4, contact_speed+.15) and abs(local_velocity[1]) < .20)


def joint_winch_velocity(plan, elapsed, actual_delta, max_speed, *, clamping, loaded):
    """Combine spool feedforward with position tracking and the opening guard."""
    delta, speed = plan.sample_winch(elapsed + .01)
    if not clamping:
        delta = min(delta, plan.open_delta)
        speed = min(speed, 0.) if delta >= plan.open_delta else speed
    command = speed + 8.*(delta - actual_delta)
    if not clamping:
        command = min(command, (plan.open_delta - actual_delta)/.03)
    if loaded:
        command = max(command, 0.)
    return float(np.clip(command, -max_speed, max_speed))
