"""Minimum-jerk splines with physical boundary derivatives."""
import numpy as np
from scipy.linalg import cho_factor, cho_solve


_DERIVATIVE_POWERS = (
    np.array([1., 1., 1., 1., 1., 1.]),
    np.array([1., 2., 3., 4., 5.]),
    np.array([2., 6., 12., 20.]),
    np.array([6., 24., 60.]),
)


def _basis(u, order):
    u = np.asarray(u)
    values = np.zeros(u.shape + (6,))
    values[..., order:] = _DERIVATIVE_POWERS[order] * u[..., None]**np.arange(6-order)
    return values


def _sample(coefficients, u, duration):
    # Evaluate position, velocity and acceleration on the same local powers.
    powers = np.array([1., u, u*u, u**3, u**4, u**5])
    return (powers @ coefficients,
            (powers[:5]*_DERIVATIVE_POWERS[1]) @ coefficients[1:]/duration,
            (powers[:4]*_DERIVATIVE_POWERS[2]) @ coefficients[2:]/duration**2)


_HERMITE = np.linalg.inv(np.vstack([_basis(u, r) for u in (0., 1.) for r in range(3)]))
_GAUSS_U, _GAUSS_W = np.polynomial.legendre.leggauss(3)
_EXACT_JERK_BASIS = _basis((_GAUSS_U + 1.) / 2., 3)
_JERK = _EXACT_JERK_BASIS @ _HERMITE
_JERK_GRAM = _JERK.T @ ((_GAUSS_W / 2.)[:, None] * _JERK)
_POWERS = np.tile(np.arange(3), 2)
_GRAM_POWERS = _POWERS[:, None] + _POWERS - 5


def _minco(points, durations, start, finish, differentiate, *, fixed_velocity_knots=(), fixed_acceleration_knots=()):
    """Eliminate internal knot derivatives from the minimum-jerk equations."""
    segment_count, dimensions = len(durations), points.shape[1]
    local = 3*np.arange(segment_count)[:, None] + np.arange(6)
    free = (3*np.arange(1, segment_count)[:, None] + [1, 2]).ravel()
    free = np.setdiff1d(free, [3*k+1 for k in fixed_velocity_knots] +
                        [3*k+2 for k in fixed_acceleration_knots])
    n = 3*(segment_count+1)
    scales = durations[:, None]**_POWERS
    grams = _JERK_GRAM * durations[:, None, None]**_GRAM_POWERS
    system = np.zeros((n, n))
    for index, gram in zip(local, grams):
        system[np.ix_(index, index)] += gram
    states = np.zeros((n, dimensions))
    states[::3] = points
    states[1:3], states[-2:] = start, finish
    if len(free):
        factor = cho_factor(system[np.ix_(free, free)], check_finite=False)
        states[free] = cho_solve(factor, -(system[free] @ states), check_finite=False)
    hermite = _HERMITE[None, :, :] * scales[:, None, :]
    coefficients = hermite @ states[local]
    if not differentiate:
        return coefficients

    # H_ff ds_f = -(H_fq ds_q + dH_f* s). Solve all waypoint and log-time
    # directions with the same factorization used for the forward solve.
    waypoint_count = (segment_count-1)*dimensions
    parameter_count = waypoint_count+segment_count
    ds = np.zeros((n, dimensions, parameter_count))
    ds[3:3*segment_count:3, :, :waypoint_count] = np.eye(waypoint_count).reshape(segment_count-1, dimensions, waypoint_count)
    rhs = -(system[free] @ ds.reshape(n, -1)).reshape(len(free), dimensions, parameter_count)
    for segment, index in enumerate(local):
        time_rhs = np.zeros((n, dimensions))
        time_rhs[index] = (grams[segment] * _GRAM_POWERS) @ states[index]
        rhs[:, :, waypoint_count + segment] -= time_rhs[free]
    ds[free] = cho_solve(factor, rhs.reshape(len(free), -1), check_finite=False).reshape(rhs.shape)
    dc = np.einsum('sij,sjdp->sidp', hermite, ds[local])
    for segment in range(segment_count):
        dc[segment, :, :, waypoint_count + segment] += (hermite[segment] * _POWERS) @ states[local[segment]]
    return coefficients, dc


class MinimumJerk:
    def __init__(self, points, durations, *, start_velocity=None, start_acceleration=None,
                 end_velocity=None, end_acceleration=None):
        points = np.asarray(points, dtype=float)
        self.durations = np.asarray(durations, dtype=float)
        self.knots = np.r_[0., np.cumsum(self.durations)]
        if (points.ndim != 2 or len(points) != len(self.knots) or not len(self.durations)
                or np.any(self.durations <= 0.) or not np.isfinite(self.knots[-1])):
            raise ValueError('Expected one positive duration per waypoint interval')
        zero = np.zeros(points.shape[1])
        start = [zero if value is None else value for value in (start_velocity, start_acceleration)]
        end = [zero if value is None else value for value in (end_velocity, end_acceleration)]
        self.coefficients = _minco(points, self.durations, start, end, False)

    def __call__(self, time):
        time = float(np.clip(time, 0., self.knots[-1]))
        segment = min(len(self.durations)-1, np.searchsorted(self.knots[1:], time, side='right'))
        duration = self.durations[segment]
        u = (time-self.knots[segment])/duration
        return _sample(self.coefficients[segment], u, duration)

    def sample_many(self, times):
        """Return position, velocity and acceleration for an array of times."""
        times = np.clip(np.asarray(times, dtype=float), 0., self.knots[-1])
        segments = np.searchsorted(self.knots[1:], times, side='right')
        segments = np.minimum(segments, len(self.durations)-1)
        duration = self.durations[segments]
        u = (times-self.knots[segments])/duration
        coefficients = self.coefficients[segments]
        return tuple((_basis(u, order)[..., None, :] @ coefficients)[..., 0, :]
                     / duration[..., None]**order for order in range(3))
