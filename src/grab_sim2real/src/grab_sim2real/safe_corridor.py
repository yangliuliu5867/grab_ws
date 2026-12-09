"""Axis-aligned safe corridors and constrained minimum-jerk flight segments."""
from heapq import heappop, heappush
from itertools import product
from math import comb

import numpy as np
from scipy.optimize import LinearConstraint, minimize

from .minco import MinimumJerk, _HERMITE, _JERK_GRAM, _POWERS, _sample


_POWER_TO_BEZIER = np.array([[comb(i, j) / comb(5, j) if j <= i else 0.
                             for j in range(6)] for i in range(6)])


def obstacle_boxes(boxes):
    """Validate [xmin, ymin, zmin, xmax, ymax, zmax] rows."""
    boxes = np.asarray(boxes, dtype=float)
    if boxes.shape == (0,):
        return np.empty((0, 2, 3))
    if (boxes.ndim != 2 or boxes.shape[1] != 6 or not np.isfinite(boxes).all()
            or np.any(boxes[:, :3] >= boxes[:, 3:])):
        raise ValueError('Expected obstacle rows with finite XYZ minima and maxima')
    return boxes.reshape(-1, 2, 3)


def inflate(boxes, envelope):
    """Convert obstacles into forbidden positions of the vehicle reference point."""
    below, above = envelope
    return boxes + np.array([-above, below])


def _clear(lower, upper, boxes):
    return not np.any(np.all((boxes[:, 0] <= upper) & (boxes[:, 1] >= lower), axis=1))


def _path(start, goal, boxes, bounds):
    """Search a rectilinear grid of endpoints and displaced obstacle faces."""
    if _clear(np.minimum(start, goal), np.maximum(start, goal), boxes):
        return np.stack((start, goal))
    lower, upper = bounds
    margin = .06
    axes = [np.unique(np.clip(np.r_[start[i], goal[i], lower[i], upper[i],
                                    boxes[:, 0, i]-margin, boxes[:, 1, i]+margin],
                              lower[i], upper[i])) for i in range(3)]
    first, last = (tuple(int(np.searchsorted(axis, point[i])) for i, axis in enumerate(axes))
                   for point in (start, goal))

    def coordinate(index):
        return np.array([axis[j] for axis, j in zip(axes, index)])

    queue = [(float(np.abs(start-goal).sum()), 0., first)]
    costs = {first: 0.}
    parents = {}
    while queue:
        _, cost, current = heappop(queue)
        if cost != costs[current]:
            continue
        if current == last:
            route = [goal]
            while current != first:
                current = parents[current]
                route.append(coordinate(current))
            return np.asarray(route[::-1])
        if len(costs) > 30000:
            raise ValueError('Obstacle grid exceeds the corridor search budget')
        here = coordinate(current)
        for axis, step in product(range(3), (-1, 1)):
            neighbor = list(current)
            neighbor[axis] += step
            if not 0 <= neighbor[axis] < len(axes[axis]):
                continue
            neighbor = tuple(neighbor)
            there = coordinate(neighbor)
            travel = cost+abs(there[axis]-here[axis])
            if travel >= costs.get(neighbor, np.inf):
                continue
            if _clear(np.minimum(here, there), np.maximum(here, there), boxes):
                costs[neighbor] = travel
                parents[neighbor] = current
                heappush(queue, (travel+float(np.abs(there-goal).sum()), travel, neighbor))
    raise ValueError('No collision-free path between the requested points')


def _corridors(start, goal, boxes, bounds):
    route = _path(start, goal, boxes, bounds)
    points, cells = [route[0]], []
    i = 0
    while i < len(route)-1:
        for j in range(len(route)-1, i, -1):
            lower, upper = np.minimum(route[i], route[j]), np.maximum(route[i], route[j])
            if _clear(lower, upper, boxes):
                break
        # Expand each face while keeping the entire box clear. Adjacent cells
        # share the waypoint and have room to round the corner.
        for face in range(6):
            axis, is_upper = face % 3, face >= 3
            start_face = (upper if is_upper else lower)[axis]
            expanded = min(bounds[1, axis], start_face+.35) if is_upper else max(bounds[0, axis], start_face-.35)
            face_vector = upper if is_upper else lower
            good = start_face
            for _ in range(12):
                candidate = (good+expanded)/2.
                face_vector[axis] = candidate
                if _clear(lower, upper, boxes):
                    good = candidate
                else:
                    expanded = candidate
            face_vector[axis] = good
        points.append(route[j])
        cells.append((lower, upper))
        i = j
    return np.asarray(points), np.asarray(cells)


def _bezier(coefficients):
    return _POWER_TO_BEZIER @ coefficients


def _split(control):
    levels = [control]
    while len(levels[-1]) > 1:
        levels.append((levels[-1][:-1]+levels[-1][1:])/2.)
    return np.array([row[0] for row in levels]), np.array([row[-1] for row in levels[::-1]])


def _subdivide(controls, depth):
    """Subdivide a batch of Bézier control polygons at their midpoints."""
    for _ in range(depth):
        levels = [controls]
        while levels[-1].shape[1] > 1:
            row = levels[-1]
            levels.append((row[:, :-1]+row[:, 1:])/2.)
        left = np.stack([row[:, 0] for row in levels], axis=1)
        right = np.stack([row[:, -1] for row in reversed(levels)], axis=1)
        controls = np.stack((left, right), axis=1).reshape(-1, *controls.shape[1:])
    return controls


def curve_clear(coefficients, boxes, depth=10):
    """Conservatively certify polynomial segments against forbidden boxes."""
    pending = [(control, depth) for control in _bezier(coefficients)]
    while pending:
        control, remaining = pending.pop()
        if _clear(control.min(axis=0), control.max(axis=0), boxes):
            continue
        if not remaining:
            return False
        pending.extend((half, remaining-1) for half in _split(control))
    return True


def _constrain_spline(spline, points, corridors, velocity, acceleration,
                      end_velocity=None, end_acceleration=None):
    # First try the unconstrained minimum jerk solution. If it leaves a
    # corridor, optimize the shared knot derivatives with linear Bezier bounds.
    lower, upper = corridors[:, 0, None, :], corridors[:, 1, None, :]
    control = _bezier(spline.coefficients)
    if np.all(control >= lower-1e-9) and np.all(control <= upper+1e-9):
        return True

    n = len(points)-1
    local = 3*np.arange(n)[:, None] + np.arange(6)
    free = (3*np.arange(1, n)[:, None] + [1, 2]).ravel()
    durations = spline.durations
    hermite = _HERMITE[None] * durations[:, None, None]**_POWERS
    fixed = np.zeros((3*(n+1), 3))
    fixed[::3], fixed[1], fixed[2] = points, velocity, acceleration
    fixed[-2] = np.zeros(3) if end_velocity is None else end_velocity
    fixed[-1] = np.zeros(3) if end_acceleration is None else end_acceleration
    coefficients = hermite @ fixed[local]
    constant = _bezier(coefficients)
    if not len(free):
        return False
    selectors = np.eye(len(fixed))[:, free][local]
    mapping = (_POWER_TO_BEZIER @ hermite @ selectors).reshape(6*n, -1)
    scaled = durations[:, None, None]**_POWERS[None, :, None] * selectors
    grams = _JERK_GRAM/durations[:, None, None]**5
    hessian = np.einsum('ski,skl,slj->ij', scaled, grams, scaled)
    cross = np.einsum('ski,skl,sld->id', scaled, grams, durations[:, None, None]**_POWERS[None, :, None]*fixed[local])
    derivatives = np.zeros((len(free), 3))
    for axis in range(3):
        low = (lower[:, :, axis]-constant[:, :, axis]).ravel()
        high = (upper[:, :, axis]-constant[:, :, axis]).ravel()
        active = np.any(mapping != 0., axis=1)
        if np.any(low[~active] > 1e-8) or np.any(high[~active] < -1e-8):
            return False

        def cost(x):
            linear = hessian @ x
            return float((.5*linear+cross[:, axis]) @ x), linear+cross[:, axis]

        result = minimize(cost, derivatives[:, axis], jac=True, method='SLSQP',
                          constraints=[LinearConstraint(mapping[active], low[active], high[active])],
                          options={'maxiter': 80, 'ftol': 1e-9})
        if result.success:
            derivatives[:, axis] = result.x
        elif np.any(low > 1e-8) or np.any(high < -1e-8):
            return False
    fixed[free] = derivatives
    spline.coefficients = hermite @ fixed[local]
    control = _bezier(spline.coefficients)
    return bool(np.all(control >= lower-1e-8) and np.all(control <= upper+1e-8))


def _norm_bound(controls):
    # Splitting preserves the convex-hull certificate and tightens the bound
    # for a quintic's derivative peaks between the knots.
    controls = _subdivide(controls, 3)
    return np.max(np.linalg.norm(controls, axis=-1))


def corridor_flight(start, goal, boxes, bounds, *, velocity=None, acceleration=None,
                    speed_limit=.8, acceleration_limit=2., retime=False, coupled_constraint=None,
                    end_velocity=None, end_acceleration=None):
    """Find overlapping free boxes and fit a continuously contained C2 spline."""
    start, goal, bounds = map(lambda value: np.asarray(value, dtype=float), (start, goal, bounds))
    velocity = np.zeros(3) if velocity is None else np.asarray(velocity, dtype=float)
    acceleration = np.zeros(3) if acceleration is None else np.asarray(acceleration, dtype=float)
    end_velocity = np.zeros(3) if end_velocity is None else np.asarray(end_velocity, dtype=float)
    end_acceleration = np.zeros(3) if end_acceleration is None else np.asarray(end_acceleration, dtype=float)
    if any(value.shape != (3,) for value in (velocity, acceleration, end_velocity, end_acceleration)):
        raise ValueError('Boundary derivatives must be three-dimensional vectors')
    if (not np.isfinite(np.r_[start, goal, velocity, acceleration, end_velocity, end_acceleration, bounds.ravel(),
                              speed_limit, acceleration_limit]).all()
            or min(speed_limit, acceleration_limit) <= 0.
            or max(np.linalg.norm(velocity), np.linalg.norm(end_velocity)) > speed_limit
            or max(np.linalg.norm(acceleration), np.linalg.norm(end_acceleration)) > acceleration_limit):
        raise ValueError('Boundary derivatives exceed the corridor flight limits')
    for point in (start, goal):
        if not np.all((bounds[0] <= point) & (point <= bounds[1])) or not _clear(point, point, boxes):
            raise ValueError('Corridor endpoint lies outside free flight space')
    points, corridors = _corridors(start, goal, boxes, bounds)
    distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
    durations = np.maximum.reduce((np.full(len(distances), .3), 2.*distances/speed_limit,
                                   np.sqrt(8.*distances/acceleration_limit)))
    def fit(times):
        spline = MinimumJerk(points, times, start_velocity=velocity, start_acceleration=acceleration,
                             end_velocity=end_velocity, end_acceleration=end_acceleration)
        if not _constrain_spline(spline, points, corridors, velocity, acceleration,
                                 end_velocity, end_acceleration):
            return None, np.inf
        control = _bezier(spline.coefficients)
        dp = 5.*np.diff(control, axis=1)/times[:, None, None]
        ddp = 4.*np.diff(dp, axis=1)/times[:, None, None]
        ratio = max(_norm_bound(dp)/speed_limit, np.sqrt(_norm_bound(ddp)/acceleration_limit))
        if ratio <= 1.+1e-7 and coupled_constraint is not None and not coupled_constraint(spline):
            return spline, 1.12
        return spline, ratio

    for _ in range(6):
        spline, ratio = fit(durations)
        if spline is None:
            break
        if ratio <= 1.+1e-7:
            if retime:
                # Search shorter times while rechecking containment and all derivative bounds.
                lower, upper = min(1., max(.3/durations)), 1.
                for _ in range(6):
                    scale = (lower+upper)/2.
                    trial, bound = fit(scale*durations)
                    if bound <= 1.+1e-7:
                        spline, upper = trial, scale
                    else:
                        lower = scale
            return spline, corridors
        durations *= 1.02*ratio
    raise ValueError('Could not fit a trajectory inside the corridor flight limits')
