"""ctypes bridge for the optional 5D MINCO evaluation library."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import weakref

import numpy as np

from .minco import _EXACT_JERK_BASIS, _GAUSS_W, _HERMITE, _JERK_GRAM
from .se3_envelope import SIGNS
from .winch_kinematics import WinchKinematics


_DOUBLE_POINTER = ctypes.POINTER(ctypes.c_double)
_PARAMETER_COUNT = 19
_SCALARS = (
    'gravity', 'speed', 'approach_speed_limit', 'lift_min_forward_speed', 'firm_min_forward_speed',
    'carry_risk', 'table', 'width', 'contact_axial_offset', 'clamp_duration', 'firm_gap_weight',
    'contact_speed_tolerance', 'yaw_rate_limit', 'alignment', 'open_clearance', 'entry_clearance',
    'grip_compression', 'capture_compression', 'capture_time', 'capture_axial_limit',
)
_TABLES = (
    'kinematics', 'kinematics_first', 'kinematics_second',
    'planes', 'obstacle_vertices', 'obstacle_axes', 'collision_vertices',
    'u', 'weights', 'basis', 'hard_u', 'hard_weights', 'hard_basis',
    'hermite', 'jerk_gram', 'jerk_basis', 'jerk_weights', 'velocity_hull',
)
_REPORT_NAMES = (
    'yaw_rate_rad_s', 'coupled_clearance_m', 'table_clearance_m', 'approach_gap_m', 'entry_corridor_m',
    'contact_position_m', 'entry_gap_at_contact_m', 'capture_axial_m', 'capture_gap_m', 'clamp_lateral_m',
    'contact_closing_speed_m_s', 'clamp_height_m', 'clamp_vertical_speed_m_s', 'firm_gap_m',
    'clamp_duration_s', 'contact_speed_m_s', 'contact_tilt', 'minimum_thrust_m_s2', 'maximum_thrust_m_s2',
    'winch_travel_m', 'winch_speed_m_s', 'approach_pitch', 'approach_speed_m_s', 'retreat_reverse_speed_m_s',
)
_OBJECTIVE, _VIOLATIONS, _PHYSICAL, _CONDENSED = range(4)


class _Parameters(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in (
        'samples', 'hard_samples', 'kinematics_count', 'planes_per_segment', 'obstacles',
    )] + [
        ('start', ctypes.c_double * 15), ('finish', ctypes.c_double * 15),
        ('center', ctypes.c_double * 3), ('contact_center', ctypes.c_double * 3),
        ('axis', ctypes.c_double * 3), ('side', ctypes.c_double * 3),
        ('thrust_limit', ctypes.c_double * 4),
    ] + [(name, ctypes.c_double) for name in (*_SCALARS, 'delta_max', 'v_max')]


class _Config(ctypes.Structure):
    _fields_ = [('parameters', _Parameters)] + [(name, _DOUBLE_POINTER) for name in _TABLES]


def _library_candidates():
    package = Path(__file__).resolve().parent
    roots = (package, package.parents[1] / 'cpp' / 'build')
    for variable in ('LD_LIBRARY_PATH', 'DYLD_LIBRARY_PATH'):
        roots += tuple(Path(path) for path in os.environ.get(variable, '').split(os.pathsep) if path)
    roots += tuple(Path(path) / 'lib' for path in os.environ.get('CMAKE_PREFIX_PATH', '').split(os.pathsep) if path)
    roots += tuple(parent / 'devel' / 'lib' for parent in package.parents)
    roots += tuple(parent / 'lib' for parent in package.parents)
    names = ('libgrab_minco_cpp.dylib', 'libgrab_minco_cpp.so')
    for directory in dict.fromkeys(roots):
        for name in names:
            path = directory / name
            if path.is_file():
                yield str(path)
    yield from names


@lru_cache(maxsize=1)
def _load_library():
    signatures = {
        'grab_abi_version': (ctypes.c_int, ()),
        'grab_problem_create': (ctypes.c_void_p, (ctypes.POINTER(_Config),)),
        'grab_problem_destroy': (None, (ctypes.c_void_p,)),
        'grab_problem_rows': (ctypes.c_int, (ctypes.c_void_p, ctypes.c_int)),
        'grab_problem_evaluate': (ctypes.c_int, (
            ctypes.c_void_p, _DOUBLE_POINTER, ctypes.c_int, _DOUBLE_POINTER, _DOUBLE_POINTER, _DOUBLE_POINTER)),
        'grab_problem_winch_constraints': (ctypes.c_int, (
            ctypes.c_void_p, _DOUBLE_POINTER, ctypes.c_int, _DOUBLE_POINTER, _DOUBLE_POINTER)),
        'grab_problem_trajectory': (ctypes.c_int, (
            ctypes.c_void_p, _DOUBLE_POINTER, _DOUBLE_POINTER, _DOUBLE_POINTER, _DOUBLE_POINTER)),
    }
    for path in _library_candidates():
        try:
            library = ctypes.CDLL(path)
            for name, (result, args) in signatures.items():
                function = getattr(library, name)
                function.restype, function.argtypes = result, args
            if library.grab_abi_version() == 1:
                return library
        except (OSError, AttributeError):
            continue
    return None


def _pointer(array):
    return array.ctypes.data_as(_DOUBLE_POINTER)


def _params_pointer(params):
    params = np.ascontiguousarray(params, dtype=np.float64)
    if params.shape != (_PARAMETER_COUNT,):
        raise ValueError('Expected 19 MINCO parameters')
    return _pointer(params)


def _check(status):
    if status != 0:
        raise ValueError('Native 5D MINCO evaluation failed')


class _NativeProblem:
    def __init__(self, library, problem, quadrature, velocity_hull):
        state = _Parameters()
        state.samples = problem.samples
        state.hard_samples = max(problem.samples, 97)
        kin = problem.kinematics
        state.kinematics_count = len(kin.coefficients)
        planes, obstacles = problem.corridor_halfspaces, problem.obstacle_vertices
        state.planes_per_segment = 0 if planes is None else planes.shape[1]
        state.obstacles = 0 if obstacles is None else len(obstacles)
        state.start[:] = np.concatenate((problem.start, problem.start_derivatives.ravel()))
        state.finish[:] = np.concatenate((problem.finish, problem.finish_derivatives.ravel()))
        for field in ('center', 'contact_center', 'axis', 'side', 'thrust_limit'):
            getattr(state, field)[:] = getattr(problem, field)
        for field in _SCALARS:
            setattr(state, field, getattr(problem, field))
        state.delta_max, state.v_max = kin.delta_max, kin.v_max

        below, above = problem.collision_envelope
        vertices = (above-below)/2. + SIGNS*(above+below)/2.
        config = _Config(state)
        tables = (kin.coefficients, kin.first, kin.second, planes, obstacles,
                  problem.obstacle_axes, vertices, *quadrature(state.samples), *quadrature(state.hard_samples),
                  _HERMITE, _JERK_GRAM, _EXACT_JERK_BASIS, _GAUSS_W, velocity_hull())
        buffers = [np.ascontiguousarray(table, dtype=np.float64) if table is not None else None for table in tables]
        for field, buffer in zip(_TABLES, buffers):
            setattr(config, field, None if buffer is None else _pointer(buffer))
        self._library = library
        self._handle = library.grab_problem_create(ctypes.byref(config))
        if not self._handle:
            raise ValueError('Could not create native 5D MINCO problem')
        weakref.finalize(self, library.grab_problem_destroy, self._handle)
        self._rows = {mode: library.grab_problem_rows(self._handle, mode)
                      for mode in (_PHYSICAL, _CONDENSED)}

    def evaluate(self, params, *, violations=False, physical_constraints=False, condensed=False):
        if physical_constraints:
            mode = _CONDENSED if condensed else _PHYSICAL
        else:
            mode = _VIOLATIONS if violations else _OBJECTIVE
        rows = self._rows.get(mode, 1)
        values = np.empty(rows)
        jacobian = np.empty((rows, _PARAMETER_COUNT))
        report = np.empty(len(_REPORT_NAMES)) if mode == _VIOLATIONS else None
        _check(self._library.grab_problem_evaluate(
            self._handle, _params_pointer(params), mode, _pointer(values), _pointer(jacobian),
            None if report is None else _pointer(report)))
        if physical_constraints:
            return values, jacobian
        if report is not None:
            return values[0], jacobian[0], {name: value for name, value in zip(_REPORT_NAMES, report)
                                            if not np.isnan(value)}
        return values[0], jacobian[0]

    def winch_constraints(self, params, *, condition_start=False):
        values, jacobian = np.empty(16), np.empty((16, _PARAMETER_COUNT))
        _check(self._library.grab_problem_winch_constraints(
            self._handle, _params_pointer(params), condition_start, _pointer(values), _pointer(jacobian)))
        return values, jacobian

    def _trajectory_data(self, params):
        duration, coefficients = np.empty(4), np.empty((4, 6, 5))
        jacobian = np.empty((4, 6, 5, _PARAMETER_COUNT))
        _check(self._library.grab_problem_trajectory(
            self._handle, _params_pointer(params), _pointer(duration), _pointer(coefficients), _pointer(jacobian)))
        return duration, coefficients, jacobian


def create_problem(problem, quadrature, velocity_hull):
    """Use the native backend when available for the calibrated polynomial model."""
    if os.environ.get('GRAB_MINCO_BACKEND') == 'python' or type(problem.kinematics) is not WinchKinematics:
        return problem
    library = _load_library()
    return problem if library is None else _NativeProblem(library, problem, quadrature, velocity_hull)
