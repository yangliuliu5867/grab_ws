from __future__ import annotations

import ast
import math
import os
import py_compile
import threading
import xml.etree.ElementTree as ET
from dataclasses import fields, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from grab_sim2real import _minco_cpp, joint_optimizer
from grab_sim2real.actuator_interface import ActuatorConfig, ActuatorInterface
from grab_sim2real.ctbr_residual import RATE_LIMIT
from grab_sim2real.m2006_grasp_detector import (
    CurrentGraspConfig,
    M2006GraspDetector,
    SpoolMapper,
    SpoolMappingConfig,
)
from grab_sim2real.minco import MinimumJerk
from grab_sim2real.ros_bridge_core import (
    HORIZON_DT,
    HORIZON_POINTS,
    MocapTargetConfig,
    MocapTargetTracker,
    PlannerConfig,
    PlannerRuntime,
    ResidualBridgeConfig,
    ResidualBridgeRuntime,
    check_dynamic_grasp_window,
    target_pose_mismatch,
)
from grab_sim2real.se3_envelope import curve_separation, flat_rotation
from grab_sim2real.thrust_residual import THRUST_LIMIT

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_ROOT.parent
SIM2REAL_LAUNCH = PKG_ROOT / 'launch' / 'sim2real_grasp.launch'
FSM_LAUNCH_DIR = SRC_ROOT / 'fsm_ctrl' / 'fsm_ctrl' / 'launch'
SWARM_LAUNCH = FSM_LAUNCH_DIR / 'swarm.launch'
ESTIMATOR_LAUNCH = FSM_LAUNCH_DIR / 'px4_estimator.launch'
LOCALIZATION_LAUNCH = SRC_ROOT / 'real_flight_bringup' / 'launch' / 'localization.launch'


def test_minimum_jerk_batch_matches_scalar_at_and_between_knots():
    spline = MinimumJerk([[0., 0.], [1., 2.], [1.3, -.5]], [.65, 1.2],
                         start_velocity=[.1, -.2], end_acceleration=[.3, -.1])
    times = np.array([2., -.2, .65, .1, .99, spline.knots[-1], 0.])
    expected = tuple(np.stack(values) for values in zip(*(spline(t) for t in times)))
    for actual, scalar in zip(spline.sample_many(times), expected):
        np.testing.assert_allclose(actual, scalar, atol=1.e-12)
    assert all(values.shape == (0, 2) for values in spline.sample_many([]))


@pytest.mark.parametrize('boxes', [(), np.empty((0, 2, 3))])
def test_empty_box_curve_separation_does_not_sample_plan(boxes):
    assert curve_separation(object(), boxes) == np.inf


@pytest.mark.parametrize(('q', 'minimum_at'), [
    ([.12, -.8, 1.], .4),
    ([.12, .2, -.4], 1.),
    ([.12, .2, .4], 0.),
])
def test_stationary_open_winch_constraint_uses_quadratic_minimum(q, minimum_at, monkeypatch):
    problem = joint_optimizer._Problem.__new__(joint_optimizer._Problem)
    problem.start = np.zeros(5)
    problem.start_derivatives = np.zeros((2, 5))
    problem.finish = np.zeros(5)
    problem.finish_derivatives = np.zeros((2, 5))
    problem.kinematics = SimpleNamespace(delta_max=1., v_max=1.)
    coefficients = np.zeros((4, 6, 5))
    coefficients[0, 3:, 3] = q
    jacobian = np.zeros((4, 6, 5, 19))
    jacobian[0, 3:, 3, :3] = np.eye(3)
    monkeypatch.setattr(problem, '_trajectory_data', lambda _: (np.ones(4), coefficients, jacobian))

    params = np.zeros(19)
    original, original_jacobian = problem.winch_constraints(params)
    conditioned, conditioned_jacobian = problem.winch_constraints(params, condition_start=True)
    basis = np.array([1., minimum_at, minimum_at**2])
    assert conditioned[0] == pytest.approx(basis @ q)
    np.testing.assert_allclose(conditioned_jacobian[0, :3], basis)
    np.testing.assert_array_equal(conditioned[1:], original[1:])
    np.testing.assert_array_equal(conditioned_jacobian[1:], original_jacobian[1:])

    for boundary in (problem.start[3:], problem.start_derivatives[0, 3:],
                     problem.start_derivatives[1, 3:]):
        boundary[0] = .01
        original, original_jacobian = problem.winch_constraints(params)
        conditioned, conditioned_jacobian = problem.winch_constraints(params, condition_start=True)
        np.testing.assert_array_equal(conditioned, original)
        np.testing.assert_array_equal(conditioned_jacobian, original_jacobian)
        boundary[0] = 0.


@pytest.mark.parametrize(('full_row_succeeds', 'coupled', 'expected_rows', 'physical_residual'), [
    (True, False, [43, 2165], None),
    (True, True, [51, 2941], None),
    (True, False, [43, 2165], -3.04e-7),
    (False, False, [43, 2165], None),
])
def test_joint_optimizer_checks_original_margins_after_slsqp(
    monkeypatch, full_row_succeeds, coupled, expected_rows, physical_residual,
):
    monkeypatch.setenv('GRAB_MINCO_BACKEND', 'python')
    real_minimize = joint_optimizer.minimize
    real_evaluate = joint_optimizer._Problem.evaluate
    row_counts = []
    original_margins = []
    full_row_finished = False

    def minimize(fun, x, **kwargs):
        nonlocal full_row_finished
        if kwargs['method'] == 'SLSQP':
            constraints = kwargs['constraints'][0]
            count = len(constraints['fun'](x))
            row_counts.append(count)
            assert constraints['jac'](x).shape == (count, len(x))
            if len(row_counts) == 1 or not full_row_succeeds:
                # Claim convergence at the infeasible Stage-1 point.
                return SimpleNamespace(x=x.copy(), success=True)
            result = real_minimize(fun, x, **kwargs)
            full_row_finished = True
            return result
        return real_minimize(fun, x, **kwargs)

    def evaluate(problem, params, **kwargs):
        result = real_evaluate(problem, params, **kwargs)
        if kwargs.get('physical_constraints') and not kwargs.get('condensed'):
            if full_row_finished and physical_residual is not None:
                # Reproduce the physical-margin residual observed after SLSQP in the flight bag.
                margins = result[0].copy()
                margins[np.argmin(margins)] = physical_residual
                result = (margins, result[1])
            original_margins.append((problem.winch_constraints(params)[0], result[0]))
        return result

    monkeypatch.setattr(joint_optimizer, 'minimize', minimize)
    monkeypatch.setattr(joint_optimizer._Problem, 'evaluate', evaluate)

    def solve():
        kinematics = joint_optimizer.default_kinematics().with_overrides(v_max_m_s=.1768)
        corridor = np.tile([1., 0., 0., 8.], (4, 1, 1)) if coupled else None
        obstacles = [[[5., 2., .3], [6., 3., 2.]]] if coupled else None
        return joint_optimizer.optimize_joint_grasp(
            [0., 0., 1.2], [0., 0., 0.], [1.5, 0., .8], 0.,
            initial_yaw=0., kinematics=kinematics, grasp_speed=.4, entry_gap_margin=.03,
            payload_mass=.30, approach_speed_limit=1.2, yaw_rate_limit=1.2,
            firm_min_forward_speed=.26, lift_forward=.25+.35*.26,
            corridor_halfspaces=corridor, obstacles=obstacles)

    if full_row_succeeds:
        assert solve().converged
        assert all(np.all(margins >= -1.e-5) for margins in original_margins[-1])
        if physical_residual is not None:
            assert np.min(original_margins[-1][1]) == pytest.approx(physical_residual)
    else:
        with pytest.raises(ValueError, match='Could not certify the optimized pickup hard constraints'):
            solve()
        assert any(np.any(margins < -1.e-5) for margins in original_margins[-1])
    assert row_counts == expected_rows


@pytest.mark.parametrize('coupled', [False, True])
def test_native_minco_matches_python_reference(monkeypatch, coupled):
    if _minco_cpp._load_library() is None:
        pytest.skip('Optional MINCO shared library is not built')
    monkeypatch.delenv('GRAB_MINCO_BACKEND', raising=False)
    yaw = .26 if coupled else 0.
    center = np.array([0., 0., .8])
    corridor = np.tile([[1., .1, .2, .8], [0., 0., -1., .1]], (4, 1, 1)) if coupled else None
    vertices = np.array([[[.3, -.1, .9], [.55, .18, 1.15]]]) if coupled else None
    if coupled:
        vertices = vertices[:, :1] + (joint_optimizer.SIGNS[None]+1.)/2.*(vertices[:, 1:]-vertices[:, :1])
        vertices = vertices @ joint_optimizer.rotz(.14)
    problem = joint_optimizer._Problem(
        np.array([-1.5, .12 if coupled else 0., 1.2]), np.zeros(3), np.zeros(3),
        center, yaw, np.full(3, .04), 0., .4, .30, 1.875, .01 if coupled else 0., 0.,
        -.37 if coupled else 0., joint_optimizer.default_kinematics().with_overrides(v_max_m_s=.1768),
        12, 9.8015, entry_gap_margin=.03, approach_speed_limit=1.2, yaw_rate_limit=1.2,
        firm_min_forward_speed=.26, lift_forward=.341, corridor_halfspaces=corridor,
        obstacle_vertices=vertices, obstacle_axes=joint_optimizer.rotz(.14).T,
        initial_yaw_rate=.06 if coupled else 0.)
    native = _minco_cpp.create_problem(problem, joint_optimizer._quadrature, joint_optimizer._velocity_hull_mapping)
    assert native is not problem

    perturbed = problem.seed.copy()
    perturbed[[0, 3, 7, 10, 13, 14]] += [.012, .004, -.003, .008, .04, -.02]
    if coupled:
        perturbed[16] += .05

    def compare(native_result, python_result):
        for actual, expected in zip(native_result, python_result):
            np.testing.assert_allclose(actual, expected, atol=1.e-10, rtol=1.e-10)

    for params in (problem.seed, perturbed):
        compare(native._trajectory_data(params), problem._trajectory_data(params))
        compare(native.evaluate(params), problem.evaluate(params))
        for conditioned in (False, True):
            compare(native.winch_constraints(params, condition_start=conditioned),
                    problem.winch_constraints(params, condition_start=conditioned))
        for condensed in (False, True):
            compare(native.evaluate(params, physical_constraints=True, condensed=condensed),
                    problem.evaluate(params, physical_constraints=True, condensed=condensed))
        *native_report, native_residuals = native.evaluate(params, violations=True)
        *python_report, python_residuals = problem.evaluate(params, violations=True)
        compare(native_report, python_report)
        assert native_residuals.keys() == python_residuals.keys()
        compare([native_residuals[key] for key in python_residuals], python_residuals.values())


def test_5d_minco_planner_runtime_horizon_and_calibration_gate():
    p_cfg = PlannerConfig(
        vehicle_mass_kg=1.875,
        payload_mass_kg=0.30,
        grasp_speed_m_s=0.40,
    )
    # 1) Uncalibrated actuator MUST be rejected when enforce_calibration=True
    uncal_rt = PlannerRuntime(p_cfg, ActuatorConfig(calibrated=False))
    with pytest.raises(RuntimeError, match='NOT calibrated'):
        uncal_rt.plan(
            start_pos=[0.0, 0.0, 1.0],
            start_vel=[0.0, 0.0, 0.0],
            box_center=[1.6, 0.0, 0.45],
            box_yaw=0.0,
            delivery_goal=[2.8, 0.0, 1.0],
            enforce_calibration=True,
        )

    # 2) Calibrated actuator with origin lever-arm offset plans and samples 9-point horizon
    a_cfg = ActuatorConfig(
        calibrated=True,
        delta_max_m=0.1768,
        empty_close_delta_m=0.1768,
        v_max_m_s=0.177,
        spool_radius_m=0.012,
        origin_offset_body_m=(0.01, -0.005, 0.02),
        entry_gap_margin_m=0.020,
    )
    rt = PlannerRuntime(p_cfg, a_cfg)
    mission = rt.plan(
        start_pos=[0.0, 0.0, 1.0],
        start_vel=[0.0, 0.0, 0.0],
        box_center=[1.6, 0.0, 0.45],
        box_yaw=0.0,
        delivery_goal=[2.8, 0.0, 1.0],
        initial_yaw=-np.deg2rad(60.0),
        enforce_calibration=True,
    )
    assert mission.end_time > mission.grasp_time > 0.0

    # Regression check: early in pickup (well before grasp_time), jaws must NOT clamp past open_delta
    early_t = mission.offset + 0.10
    assert early_t < mission.grasp_time - a_cfg.preclosure_lead_s
    _, early_act = rt.sample_step(early_t, measured_delta_m=0.0)
    assert not early_act.clamping
    assert early_act.phase_cmd == 'OPEN'
    assert early_act.delta_target_m <= mission.open_delta + 1e-6

    horizon = rt.sample_horizon(0.2, lift_allowed=False)
    assert horizon.shape == (HORIZON_POINTS, 11)
    assert np.isclose(HORIZON_DT, 0.05)

    cmd0, _ = rt.sample_step(0.0)
    cmd_grasp, _ = rt.sample_step(mission.grasp_time)
    assert np.isclose(cmd0['yaw'], -np.deg2rad(60.0), atol=1e-4)
    assert np.isclose(cmd_grasp['yaw'], 0.0, atol=1e-4)

    # A hover refresh must use the new measured boundary, even with a
    # previously certified pickup as its seed.
    seed = rt.hover_seed
    assert seed is not None
    refreshed_start = [0.001, 0.0, 1.0]
    refreshed = rt.plan(refreshed_start, [0., 0., 0.], [1.6, 0., .45], 0., [2.8, 0., 1.0],
                        initial_yaw=-np.deg2rad(60.0), enforce_calibration=True, previous_hover=seed)
    assert rt.hover_seed is seed
    np.testing.assert_allclose(refreshed.pickup.sample(0.0)[0], refreshed_start, atol=1.e-10)
    assert all(refreshed.pickup.constraint_violations[k] < 1.e-3 for k in rt.CRITICAL_VIOLATION_LIMITS)
    _, refreshed_act = rt.sample_step(early_t, measured_delta_m=0.)
    assert not refreshed_act.clamping
    assert refreshed_act.delta_target_m <= refreshed.open_delta + 1.e-6


def _queue_planner_target(**overrides):
    tree = ast.parse((PKG_ROOT / 'scripts' / 'grasp_planner_node.py').read_text())
    node_class = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    method = next(node for node in node_class.body if getattr(node, 'name', '') == '_queue_plan_locked')
    namespace = dict(
        math=math, np=np,
        rospy=SimpleNamespace(Time=SimpleNamespace(now=lambda: 0), loginfo=lambda *args: None),
        threading=SimpleNamespace(Thread=lambda **kwargs: SimpleNamespace(start=lambda: calls.append(kwargs))),
    )
    exec(compile(ast.Module(body=[method], type_ignores=[]), '<planner method>', 'exec'), namespace)
    calls = []
    node = SimpleNamespace(
        _planning=False, mission_start_time=None, _readiness_error=lambda now: None,
        _start_state=lambda: (), target_center=np.array([1.5, 0., .895]),
        target_yaw=.7, symmetric_target_yaw=False, delivery_goal=np.array([2., 0., .45]),
        delivery_goal_relative_to_target=True, delivery_goal_use_world_z=False,
        static_target_xy_from_takeoff=False,
        takeoff_xy=None, _prepared_plan=object(), _planning_generation=0,
        _solve_plan=None, _hover_seed=None,
    )
    vars(node).update(overrides)
    namespace['_queue_plan_locked'](node, 'test')
    return calls[0]['args'][3], node


@pytest.mark.parametrize(('relative', 'takeoff_xy', 'expected'), [
    (True, None, [3.5, 0., 1.345]),
    (True, [0.3, -0.2], [3.8, -0.2, 1.345]),
    (False, [0.3, -0.2], [2.3, -0.2, .45]),
])
def test_planner_node_snapshots_relative_delivery_goal(relative, takeoff_xy, expected):
    target, node = _queue_planner_target(
        delivery_goal_relative_to_target=relative, static_target_xy_from_takeoff=takeoff_xy is not None,
        takeoff_xy=np.asarray(takeoff_xy),
    )
    np.testing.assert_allclose(target[2], expected)
    np.testing.assert_allclose(node.target_center, [1.5, 0., .895])
    np.testing.assert_allclose(node.delivery_goal, [2., 0., .45])
    assert target[1] == .7


@pytest.mark.parametrize(('symmetric', 'start_xy', 'start_yaw', 'expected_yaw'), [
    (True, (0.3, 0.3), .04, math.pi - 3.092),
    (False, (0.3, 0.3), .04, -3.092),
    (True, (0.3, 0.3), math.pi, math.pi - 3.092),
    (True, (1.85, .34), math.pi, -3.092),
    (True, (2.05, .34), .04, math.pi - 3.092),
])
def test_planner_node_aligns_symmetric_target_yaw(symmetric, start_xy, start_yaw, expected_yaw):
    start = np.array([*start_xy, 1.4]), np.zeros(3), start_yaw, 0., 0.
    target, node = _queue_planner_target(
        _start_state=lambda: start, target_center=np.array([1.95, .34, .895]),
        target_yaw=-3.092, symmetric_target_yaw=symmetric,
    )
    assert target[1] == pytest.approx(expected_yaw)
    np.testing.assert_allclose(target[2], [3.95, .34, 1.345])
    assert node.target_yaw == -3.092


@pytest.fixture
def mocap_homing_actuator():
    tree = ast.parse((PKG_ROOT / 'scripts' / 'm2006_actuator_node.py').read_text())
    definitions = [
        node for node in tree.body if isinstance(node, ast.ClassDef) or (
            isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'PHASE_CODE_TO_STR' for target in node.targets
            )
        )
    ]
    clock = SimpleNamespace(now=10.0)
    extended_state = SimpleNamespace(LANDED_STATE_IN_AIR=2, LANDED_STATE_ON_GROUND=1)
    rospy = SimpleNamespace(loginfo=lambda *args: None, logerr=lambda *args: None,
                            logwarn_throttle=lambda *args: None,
                            Time=SimpleNamespace(now=lambda: SimpleNamespace(to_sec=lambda: clock.now)))
    namespace = dict(math=math, time=SimpleNamespace(monotonic=lambda: clock.now), rospy=rospy,
                     ExtendedState=extended_state, M2006GraspDetector=M2006GraspDetector,
                     Float64MultiArray=SimpleNamespace, Bool=SimpleNamespace, String=SimpleNamespace,
                     TriggerResponse=SimpleNamespace)
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<actuator node>', 'exec'), namespace)
    node_type = namespace['M2006ActuatorNode']
    node = node_type.__new__(node_type)
    currents, states = [], []
    pid = namespace['SimplePID']
    vars(node).update(
        _lock=threading.Lock(), control_hz=100.0, dry_run_sim=False, can_timeout_s=0.2,
        armed=True, in_air=False, last_px4_state_mono=clock.now, last_extended_state_mono=-math.inf,
        last_feedback_mono=-math.inf, auto_home_in_air=True, auto_home_attempts=0,
        auto_home_retry_at=-math.inf, tip_poses={},
        homing_stage='NONE', home_gap_m=0.2127, home_timeout_s=12.0,
        home_gap_tolerance_m=node_type.DEFAULT_HOME_GAP_TOLERANCE_M,
        encoder_raw=123, net_counts=0, motor_speed_rpm=0, current_raw=0,
        cmd_delta_m=0.0, cmd_delta_dot_m_s=0.0, cmd_phase='STOP', cmd_timeout_s=0.25,
        fast_close_delta_m=None,
        last_cmd_mono=-math.inf, last_control_phase='STOP', active_zero_hold=False,
        mapper=SpoolMapper(SpoolMappingConfig(
            calibrated=True, spool_radius_m=0.012, delta_max_m=0.18,
            empty_close_delta_m=0.17, v_max_m_s=0.18,
        )), detector=M2006GraspDetector(),
        pos_pid=pid(1.0), speed_pid=pid(1.0), _mocap_gap=lambda now: 0.225,
        home_max_current_raw=2400, _send_current_raw=currents.append,
        state_pub=SimpleNamespace(publish=lambda msg: states.append(msg.data)),
        grasp_pub=SimpleNamespace(publish=lambda _: None), status_pub=SimpleNamespace(publish=lambda _: None),
    )
    return node, clock, currents, states


@pytest.fixture
def nokov_actuator(mocap_homing_actuator):
    node, clock, _, _ = mocap_homing_actuator
    profile = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_nokov_grasp.yaml').read_text())['actuator']
    node.detector = M2006GraspDetector(CurrentGraspConfig(
        **profile['current_grasp'], empty_close_delta_m=profile['empty_close_delta_m'],
    ))
    node.mapper = SpoolMapper(SpoolMappingConfig(**{
        field.name: profile[field.name] for field in fields(SpoolMappingConfig) if field.name in profile
    }))
    node.pos_pid.kp = profile['pos_kp']
    node.pos_pid.kd = profile['pos_kd']
    node.speed_pid.kp = profile['speed_kp']
    node.speed_pid.ki = profile['speed_ki']
    node.command_mode = profile['command_mode']
    node.max_open_rpm = profile['max_open_rpm']
    node.max_output_rpm = profile['max_output_rpm']
    node.mapper.unwrapper.set_zero_here(0)
    node.last_feedback_mono = node.last_cmd_mono = clock.now
    return mocap_homing_actuator


@pytest.mark.parametrize(('phase', 'limit_key'), [
    ('OPEN', 'open_current_raw'),
    ('CLOSE', 'max_close_current_raw'),
    ('HOLD', 'hold_current_raw'),
])
def test_nokov_actuator_uses_phase_current_limit(nokov_actuator, phase, limit_key):
    node, _, currents, _ = nokov_actuator
    node.net_counts = node.mapper.delta_to_net_counts(.04)
    node.cmd_phase = phase
    node.cmd_delta_m = .10
    node.cmd_delta_dot_m_s = .6
    node.motor_speed_rpm = -100 * node.mapper.cfg.gear_ratio
    node._control_tick(None)
    assert currents[-1] == getattr(node.detector.cfg, limit_key)


@pytest.mark.parametrize('from_empty_limit', [False, True])
@pytest.mark.parametrize('direction', [1, -1])
def test_nokov_actuator_stop_returns_to_zero_after_grip(nokov_actuator, from_empty_limit, direction):
    node, clock, currents, states = nokov_actuator
    node.mapper = SpoolMapper(replace(node.mapper.cfg, direction=direction))
    node.mapper.unwrapper.set_zero_here(0)
    node.detector = M2006GraspDetector(node.detector.cfg, direction=direction)
    node.active_zero_hold = True
    position = .1768 if from_empty_limit else .10
    node.net_counts = node.mapper.delta_to_net_counts(position)
    node.cmd_phase = 'CLOSE' if from_empty_limit else 'HOLD'
    node.detector.state = (M2006GraspDetector.STATE_EMPTY_LIMIT if from_empty_limit
                           else M2006GraspDetector.STATE_CONFIRMED)
    node._control_tick(None)
    assert currents[-1] == (0 if from_empty_limit else direction * node.detector.cfg.hold_current_raw)
    assert states[-1][3:5] == ([0., 1.] if from_empty_limit else [1., 0.])

    node._cmd_cb(SimpleNamespace(data=[0., 0., .20, 0., 0., 0.]))
    clock.now += node.cmd_timeout_s + .01
    node.last_feedback_mono = clock.now
    node._control_tick(None)
    assert node.detector.state == M2006GraspDetector.STATE_IDLE
    assert states[-1][3:5] == [0., 0.]
    assert -1600 <= direction * currents[-1] < 0


@pytest.mark.parametrize('direction', [1, -1])
def test_nokov_close_maintains_current_through_overshoot_and_debounce(nokov_actuator, direction):
    node, clock, currents, states = nokov_actuator
    node.mapper = SpoolMapper(replace(node.mapper.cfg, direction=direction))
    node.mapper.unwrapper.set_zero_here(0)
    node.detector = M2006GraspDetector(node.detector.cfg, direction=direction)
    node.cmd_phase = 'CLOSE'
    node.cmd_delta_m = .1012
    node.cmd_delta_dot_m_s = -.013
    node.net_counts = node.mapper.delta_to_net_counts(.1052)
    node.motor_speed_rpm = node.mapper.delta_dot_to_output_rpm(.30) * node.mapper.cfg.gear_ratio
    for _ in range(10):
        node._control_tick(None)
        assert direction * currents[-1] >= 0
        clock.now += .01

    # The object stalls the winch just as an older planner's target recedes.
    node.cmd_delta_m = .0971
    node.net_counts = node.mapper.delta_to_net_counts(.0975)
    node.motor_speed_rpm = 0
    candidate_at = None
    for _ in range(16):
        node.current_raw = currents[-1]
        node._control_tick(None)
        assert direction * currents[-1] >= node.detector.cfg.hold_current_raw
        if node.detector.state == M2006GraspDetector.STATE_CANDIDATE:
            candidate_at = clock.now if candidate_at is None else candidate_at
            assert states[-1][3] == 0.
        if states[-1][3]:
            assert candidate_at is not None
            assert clock.now - candidate_at >= node.detector.cfg.confirm_hold_s
            break
        clock.now += .01
    assert states[-1][3] == 1.
    node.cmd_phase = 'HOLD'
    clock.now += .01
    node.current_raw = currents[-1]
    node._control_tick(None)
    assert direction * currents[-1] == node.detector.cfg.hold_current_raw


def test_nokov_close_seeks_to_empty_stroke_and_cuts_current(nokov_actuator):
    node, clock, currents, states = nokov_actuator
    node.cmd_phase = 'CLOSE'
    node.cmd_delta_m = .1012
    node.motor_speed_rpm = node.mapper.delta_dot_to_output_rpm(.04) * node.mapper.cfg.gear_ratio
    for delta in (.102, .120, .140, .164):
        node.net_counts = node.mapper.delta_to_net_counts(delta)
        node._control_tick(None)
        assert 0 < currents[-1] <= node.detector.cfg.hold_current_raw
        assert states[-1][3:5] == [0., 0.]
        clock.now += .03

    node.net_counts = node.mapper.delta_to_net_counts(node.detector.cfg.empty_close_delta_m) + 1
    node.motor_speed_rpm = node.current_raw = 0
    node._control_tick(None)
    assert currents[-1] == 0
    assert states[-1][3:5] == [0., 1.]


@pytest.mark.parametrize('direction', [1, -1])
def test_nokov_close_soft_seek_overrides_fast_feedforward_at_target(nokov_actuator, direction):
    node, clock, currents, states = nokov_actuator
    node.mapper = SpoolMapper(replace(node.mapper.cfg, direction=direction))
    node.mapper.unwrapper.set_zero_here(0)
    node.detector = M2006GraspDetector(node.detector.cfg, direction=direction)
    node.cmd_phase = 'CLOSE'
    node.cmd_delta_m, node.cmd_delta_dot_m_s = .1012, .41
    node.net_counts = node.mapper.delta_to_net_counts(.100)
    for rate in (.12, .16, .06):
        node.motor_speed_rpm = node.mapper.delta_dot_to_output_rpm(rate) * node.mapper.cfg.gear_ratio
        node._control_tick(None)
        assert currents[-1] == 0
        clock.now += .01
    node.motor_speed_rpm = 0
    node._control_tick(None)
    assert direction * currents[-1] == node.detector.cfg.hold_current_raw
    assert states[-1][3:5] == [0., 0.]

    # The actuator also holds on a stale planner HOLD command without current confirmation.
    node.cmd_phase = 'HOLD'
    clock.now += node.cmd_timeout_s + .01
    node.last_feedback_mono = clock.now
    node._control_tick(None)
    assert direction * currents[-1] == node.detector.cfg.hold_current_raw
    assert states[-1][3] == 0.


def test_nokov_fast_close_keeps_full_rate_until_soft_seek(nokov_actuator, nokov_real_box_profile):
    node, clock, currents, states = nokov_actuator
    _, _, actuator = nokov_real_box_profile
    node.fast_close_delta_m = actuator.fast_close_delta_m
    assert node.fast_close_delta_m == .120
    node.cmd_phase = 'CLOSE'
    node.cmd_delta_m, node.cmd_delta_dot_m_s = .096, .06
    node.motor_speed_rpm = node.mapper.delta_dot_to_output_rpm(.30) * node.mapper.cfg.gear_ratio
    for delta in (.048, .096, .115, .117):
        node.net_counts = node.mapper.delta_to_net_counts(delta)
        node._control_tick(None)
        assert currents[-1] == node.detector.cfg.max_close_current_raw
        clock.now += .01

    for delta in (.119, .120):
        node.net_counts = node.mapper.delta_to_net_counts(delta)
        node._control_tick(None)
        assert currents[-1] == 0
    node.motor_speed_rpm = 0
    node._control_tick(None)
    assert currents[-1] == node.detector.cfg.hold_current_raw

    clock.now += node.detector.cfg.startup_blanking_s
    node.net_counts = node.mapper.delta_to_net_counts(node.detector.cfg.empty_close_delta_m) + 1
    node._control_tick(None)
    assert currents[-1] == 0
    assert states[-1][3:5] == [0., 1.]


def test_in_air_auto_home_waits_for_feedback_and_allows_manual_retry(mocap_homing_actuator):
    node, clock, currents, states = mocap_homing_actuator
    node._extended_state_cb(SimpleNamespace(landed_state=2))
    node._control_tick(None)
    assert node.homing_stage == 'NONE'
    assert node.auto_home_attempts == 0

    node.last_feedback_mono = clock.now
    node._control_tick(None)
    assert node.homing_stage == 'MOCAP_GAP'
    assert node.auto_home_attempts == 1 and currents[-1] != 0 and states[-1][8] == 0.0

    clock.now += node.home_timeout_s + 0.1
    node.last_px4_state_mono = node.last_feedback_mono = clock.now
    node._extended_state_cb(SimpleNamespace(landed_state=2))
    node._control_tick(None)
    assert node.homing_stage == 'NONE' and currents[-1] == 0
    assert not node.mapper.unwrapper.homed
    node._extended_state_cb(SimpleNamespace(landed_state=0))
    node._extended_state_cb(SimpleNamespace(landed_state=2))
    node._control_tick(None)
    assert node.homing_stage == 'NONE'
    assert node._handle_home(None).success


def test_manual_home_checks_flight_state_and_grasp_interlocks(mocap_homing_actuator):
    node, clock, currents, states = mocap_homing_actuator
    node.last_feedback_mono = clock.now
    assert not node._handle_home(None).success
    node._extended_state_cb(SimpleNamespace(landed_state=2))
    clock.now += 1.01
    node.last_feedback_mono = clock.now
    assert not node._handle_home(None).success
    node._extended_state_cb(SimpleNamespace(landed_state=2))
    node.cmd_phase, node.last_cmd_mono = 'HOLD', clock.now
    assert not node._handle_home(None).success
    node.cmd_phase = 'STOP'
    assert node._handle_home(None).success
    node.armed = False
    node._control_tick(None)
    assert node.homing_stage == 'NONE' and currents[-1] == 0
    assert states[-1][8] == 0.0

    node._extended_state_cb(SimpleNamespace(landed_state=1))
    assert node.auto_home_attempts == 0
    assert node._handle_home(None).success
    node._mocap_gap = lambda now: node.home_gap_m
    node._control_tick(None)
    clock.now += 0.26
    node.last_feedback_mono = clock.now
    node._control_tick(None)
    node._control_tick(None)
    assert node.mapper.unwrapper.homed and states[-1][8] == 1.0


@pytest.fixture
def tick_in_air_mocap_homing(mocap_homing_actuator):
    node, clock, _, _ = mocap_homing_actuator
    del node._mocap_gap

    def tick(dt=0.01, *, left_visible=True, gap_error=0.0):
        clock.now += dt
        node.last_px4_state_mono = node.last_feedback_mono = clock.now
        node._extended_state_cb(SimpleNamespace(landed_state=2))
        if left_visible:
            node.tip_poses['left'] = ((0.0, 0.0, 0.0), 'world', clock.now, clock.now)
        gap = node.home_gap_m + gap_error
        node.tip_poses['right'] = ((gap, 0.0, 0.0), 'world', clock.now, clock.now)
        node._control_tick(None)

    return tick


def test_mocap_home_resumes_after_short_left_tip_dropout(mocap_homing_actuator, tick_in_air_mocap_homing):
    node, clock, currents, states = mocap_homing_actuator
    tick = tick_in_air_mocap_homing
    tick(gap_error=0.0139)
    assert currents[-1] != 0
    tick(dt=0.18, gap_error=0.0039)
    assert node.homing_stable_since == clock.now

    for _ in range(10):
        tick(left_visible=False, gap_error=0.0039)

    assert node._mocap_gap(clock.now) is None
    assert node.homing_stage == 'MOCAP_GAP'
    assert currents[-1] == 0 and node.speed_pid.first_run
    assert node.homing_stable_since is None and not node.mapper.unwrapper.homed

    tick(gap_error=0.0039)
    assert node.homing_stable_since == clock.now
    assert node.homing_mocap_lost_since is None
    tick(dt=0.24, gap_error=0.0039)
    assert not node.mapper.unwrapper.homed
    tick(dt=0.02, gap_error=0.0039)
    tick()
    assert node.mapper.unwrapper.homed and states[-1][8] == 1.0
    assert node.auto_home_attempts == 1


def test_mocap_home_aborts_only_after_continuous_dropout_grace(
    mocap_homing_actuator, tick_in_air_mocap_homing,
):
    node, clock, currents, _ = mocap_homing_actuator
    tick = tick_in_air_mocap_homing
    statuses = []
    node.status_pub.publish = lambda msg: statuses.append(msg.data)
    tick(gap_error=0.0139)
    tick(dt=0.05, left_visible=False)
    assert node.homing_mocap_lost_since == clock.now
    assert currents[-1] == 0 and statuses[-1] == 'HOMING_MOCAP_WAITING_FOR_POSES'

    tick(dt=node.HOME_MOCAP_LOSS_GRACE_S, left_visible=False)
    assert node.homing_stage == 'MOCAP_GAP'
    tick(left_visible=False)
    assert node.homing_stage == 'NONE' and not node.mapper.unwrapper.homed
    assert currents[-1] == 0 and statuses[-1] == 'HOMING_MOCAP_ABORTED'


def test_mocap_auto_home_retries_only_after_cooldown_and_stops_at_limit(
    mocap_homing_actuator, tick_in_air_mocap_homing,
):
    node, _, _, _ = mocap_homing_actuator
    tick = tick_in_air_mocap_homing
    for attempt in range(1, node.AUTO_HOME_MAX_ATTEMPTS + 1):
        tick(gap_error=0.0139)
        assert node.homing_stage == 'MOCAP_GAP' and node.auto_home_attempts == attempt
        tick(dt=0.05, left_visible=False)
        tick(dt=node.HOME_MOCAP_LOSS_GRACE_S + 0.01, left_visible=False)
        assert node.homing_stage == 'NONE'
        tick(dt=node.AUTO_HOME_RETRY_DELAY_S - 0.005)
        assert node.homing_stage == 'NONE' and node.auto_home_attempts == attempt

    tick(dt=node.AUTO_HOME_RETRY_DELAY_S)
    assert node.homing_stage == 'NONE'
    assert node.auto_home_attempts == node.AUTO_HOME_MAX_ATTEMPTS
    node._extended_state_cb(SimpleNamespace(landed_state=1))
    tick()
    assert node.homing_stage == 'MOCAP_GAP' and node.auto_home_attempts == 1


@pytest.mark.parametrize('reason', ['jump_fault', 'thermal_fault', 'timeout'])
def test_mocap_home_stops_on_fault_or_timeout_during_dropout_grace(
    mocap_homing_actuator, tick_in_air_mocap_homing, monkeypatch, reason,
):
    node, _, currents, _ = mocap_homing_actuator
    tick = tick_in_air_mocap_homing
    errors = []
    rospy = node._abort_mocap_home_locked.__func__.__globals__['rospy']
    monkeypatch.setattr(rospy, 'logerr', lambda message, *args: errors.append(message % args))
    node.home_timeout_s = 0.2
    tick(gap_error=0.0139)
    tick(dt=0.05, left_visible=False)
    assert node.homing_stage == 'MOCAP_GAP'

    if reason == 'jump_fault':
        node.mapper.unwrapper.jump_fault = True
    elif reason == 'thermal_fault':
        node.detector.thermal_energy_a2s = 2 * node.detector.cfg.thermal_limit_a2s
    tick(dt=0.01 if reason != 'timeout' else 0.16, left_visible=False)
    assert node.homing_stage == 'NONE' and currents[-1] == 0
    assert errors == [f'M2006 mocap homing aborted: {reason}']

    node.mapper.unwrapper.jump_fault = False
    node.detector.thermal_energy_a2s = 0.0
    tick(dt=node.AUTO_HOME_RETRY_DELAY_S + 0.01)
    assert node.homing_stage == 'NONE' and node.auto_home_attempts == 1


@pytest.mark.parametrize('gap_error', [0.017, -0.017])
def test_mocap_home_overcomes_static_friction_and_settles(mocap_homing_actuator, gap_error):
    node, clock, currents, states = mocap_homing_actuator
    node.armed = False
    node.speed_pid.kp, node.speed_pid.ki = 35.0, 0.5
    gap = node.home_gap_m + gap_error
    node._mocap_gap = lambda now: gap
    node.last_feedback_mono = clock.now
    assert node._handle_home(None).success

    dt = 0.01
    output_rpm = 0.0
    direction = math.copysign(1.0, gap_error)
    for _ in range(int(node.home_timeout_s / dt) + 2):
        clock.now += dt
        node.last_px4_state_mono = node.last_feedback_mono = clock.now
        in_tolerance = abs(gap - node.home_gap_m) <= node.home_gap_tolerance_m
        node.motor_speed_rpm = output_rpm * node.mapper.cfg.gear_ratio
        node._control_tick(None)
        current = currents[-1]
        assert abs(current) <= node.home_max_current_raw
        if in_tolerance:
            assert current * output_rpm <= 0.0
            assert node.speed_pid.integral == 0.0
        if node.homing_stage == 'NONE':
            break

        # This plant needs more current to start moving than to keep moving.
        friction = 450 if abs(output_rpm) < 0.1 else 320
        driven_rpm = math.copysign(max(0.0, abs(current) - friction) / 40.0, current)
        output_rpm += 0.25 * (driven_rpm - output_rpm)
        gap -= output_rpm * math.tau / 60 * node.mapper.cfg.spool_radius_m * dt

    assert currents[0] * direction > 450
    assert abs(gap - node.home_gap_m) <= node.home_gap_tolerance_m
    assert node.mapper.unwrapper.homed
    assert node.homing_stable_since is not None
    assert clock.now - node.homing_stable_since >= 0.25
    assert currents[-1] == 0
    node._control_tick(None)
    assert states[-1][8] == 1.0


@pytest.fixture
def live_hover_planner():
    class Time(float):
        def to_sec(self):
            return float(self)

        def is_zero(self):
            return self == 0.

        def __sub__(self, other):
            return Time(float(self) - other)

    now = Time(10.0)
    queued, phases, warnings, seeds = [], [], [], []
    mission = SimpleNamespace(solve_time_ms=500., grasp_time=1., firm_time=2., end_time=3.)
    seed = SimpleNamespace(grasp_center=np.array([1.5, 0., .895]), yaw=.7)
    candidate = SimpleNamespace(mission=mission, hover_seed=seed)

    def plan(*args, previous_hover, **kwargs):
        seeds.append(previous_hover)
        return mission

    candidate.plan = plan
    tree = ast.parse((PKG_ROOT / 'scripts' / 'grasp_planner_node.py').read_text())
    definitions = [
        node for node in tree.body
        if isinstance(node, ast.ClassDef) or isinstance(node, ast.ImportFrom) and node.module == '__future__'
    ]
    rospy = SimpleNamespace(
        Time=SimpleNamespace(now=lambda: now), Duration=float,
        loginfo=lambda *args: None, logwarn=lambda fmt, *args: warnings.append(fmt % args),
        loginfo_throttle=lambda *args: None,
    )
    namespace = dict(
        math=math, np=np, rospy=rospy, target_pose_mismatch=target_pose_mismatch,
        _quat_to_yaw=lambda _: 0.0,
        String=lambda data: data, Bool=lambda data: data, PlannerRuntime=lambda *args: candidate,
        threading=SimpleNamespace(Thread=lambda target, args, daemon:
                                  SimpleNamespace(start=lambda: queued.append((target, args)))),
    )
    exec(compile(ast.Module(body=definitions, type_ignores=[]), '<planner node>', 'exec'), namespace)
    node_type = namespace['GraspPlannerNode']
    node = node_type.__new__(node_type)
    vars(node).update(
        _lock=threading.Lock(), armed=True, offboard=True, fsm_cmd=3, prepare_in_hover=True,
        use_static_target_without_mocap=False, static_target_xy_from_takeoff=False,
        target_center=seed.grasp_center.copy(), target_yaw=seed.yaw, target_vel=np.zeros(3),
        symmetric_target_yaw=False, delivery_goal=np.array([2., 0., .45]),
        delivery_goal_relative_to_target=True, delivery_goal_use_world_z=False,
        pos=np.array([0., 0., 1.2]), hover_altitude=1.2,
        vel=np.zeros(3), yaw=0., measured_delta=0., measured_delta_dot=0.,
        pose_rx_time=now, vel_rx_time=now, target_rx_time=now, state_timeout_s=.25, target_timeout_s=.35,
        runtime=SimpleNamespace(
            cfg=None, hold_load=False, abort_mission=lambda: None, actuator=SimpleNamespace(
                config=SimpleNamespace(allow_uncalibrated_dry_run=True), stop_command=lambda *args, **kwargs: None)),
        phase_pub=SimpleNamespace(publish=phases.append), loaded_pub=SimpleNamespace(publish=lambda _: None),
        _publish_actuator=lambda _: None,
        mission_start_time=None, trajectory_id=0, _planning=False, _planning_generation=0,
        _prepared_plan=None, _hover_seed=None, _hover_since=Time(9.0), _retry_after=Time(0),
        _deferred_fsm_cmd_5=False,
    )

    def solve_queued():
        solve, args = queued.pop(0)
        solve(*args)

    return SimpleNamespace(node=node, now=now, queued=queued, phases=phases, warnings=warnings,
                           seeds=seeds, seed=seed, candidate=candidate, solve_queued=solve_queued)


def test_live_target_checks_source_age_and_rejects_reordered_poses(live_hover_planner):
    node, now = live_hover_planner.node, live_hover_planner.now
    time = type(now)
    node.target_rx_time = None
    msg = SimpleNamespace(header=SimpleNamespace(stamp=time(0.)), pose=SimpleNamespace(
        position=SimpleNamespace(x=1., y=0., z=1.), orientation=SimpleNamespace(x=0., y=0., z=0., w=1.),
    ))
    for stamp in (time(0.), now - .40):
        msg.header.stamp = stamp
        node._target_cb(msg)
        assert node.target_rx_time is None

    msg.header.stamp = now - .02
    node._target_cb(msg)
    assert node._target_pose_fresh(now, .10)
    msg.pose.position.x = 2.
    for stamp in (now - .02, now - .04):
        msg.header.stamp = stamp
        node._target_cb(msg)
        assert node.target_center[0] == 1.
    assert not node._target_pose_fresh(time(10.09), .10)


@pytest.mark.parametrize(('previous_cmd', 'landing_cmd'), [(5, 4), (0, 4), (5, 3)])
def test_planner_cmd4_stops_with_zero_target(live_hover_planner, previous_cmd, landing_cmd):
    node = live_hover_planner.node
    node.fsm_cmd = previous_cmd
    node.mission_start_time = live_hover_planner.now if previous_cmd == 5 else None
    node.measured_delta = .12
    node.runtime = PlannerRuntime()
    node.runtime.confirmed_latch = True
    node.runtime.mocap_lift_started_s = 1.0
    actuator_commands, loaded = [], []
    node._publish_actuator = actuator_commands.append
    node.loaded_pub = SimpleNamespace(publish=loaded.append)

    node._fsm_cb(SimpleNamespace(data=landing_cmd))

    assert node.mission_start_time is None
    assert not node.runtime.hold_load
    assert len(actuator_commands) == 1
    command = actuator_commands[0]
    if landing_cmd == 4:
        assert command.phase_cmd == 'STOP' and command.delta_target_m == 0.
        assert loaded == [False]
    else:
        assert command.phase_cmd == 'HOLD' and command.delta_target_m == .12
        assert loaded == [True]


def test_live_hover_activates_prepared_plan_without_another_solve(live_hover_planner):
    hover = live_hover_planner
    hover.node._prepare_in_hover_locked(hover.now)
    hover.solve_queued()
    assert hover.phases == ['planning', 'plan_ready']
    hover.node._fsm_cb(SimpleNamespace(data=5))
    assert hover.node.runtime is hover.candidate
    assert hover.node.mission_start_time == hover.now
    assert hover.node.trajectory_id == 1
    assert not hover.queued


@pytest.mark.parametrize(('position_drift', 'yaw_drift', 'error'), [
    (.03, 0., None),
    (0., 4., None),
    (.041, 0., 'target position drift'),
    (0., 6.1, 'target yaw drift'),
])
def test_live_hover_refreshes_target_drift(live_hover_planner, position_drift, yaw_drift, error):
    hover = live_hover_planner
    hover.node._prepare_in_hover_locked(hover.now)
    hover.solve_queued()
    hover.node.target_center[0] += position_drift
    hover.node.target_yaw += math.radians(yaw_drift)
    if error:
        assert hover.node._prepared_plan_error(hover.now).startswith(error)
    else:
        assert hover.node._prepared_plan_error(hover.now) is None
    hover.node._prepare_in_hover_locked(hover.now)
    assert (hover.node._prepared_plan is None) == bool(error)
    assert len(hover.queued) == 1
    hover.solve_queued()
    assert hover.seeds[-1] is (None if error else hover.seed)
    assert hover.phases[-1] == 'plan_ready'


def test_live_hover_rejects_target_drift_during_solve(live_hover_planner):
    hover = live_hover_planner
    hover.node._prepare_in_hover_locked(hover.now)
    hover.node.target_center[0] += .05
    hover.solve_queued()
    assert hover.node._prepared_plan is None
    assert hover.phases[-1] == 'idle'
    assert 'target position drift' in hover.warnings[-1]


@pytest.mark.parametrize('solve_in_progress', [False, True])
def test_moving_mocap_target_falls_back_to_cmd_5_solve(live_hover_planner, solve_in_progress):
    hover = live_hover_planner
    hover.node._prepare_in_hover_locked(hover.now)
    if not solve_in_progress:
        hover.solve_queued()
    hover.node.target_vel[0] = .081
    hover.node._fsm_cb(SimpleNamespace(data=5))
    assert hover.node.mission_start_time is None
    if solve_in_progress:
        hover.solve_queued()
    _, args = hover.queued[0]
    assert args[1] == 'fsm_cmd_5'
    assert not args[4]
    hover.solve_queued()
    assert hover.node.mission_start_time == hover.now


def test_stationary_mocap_target_refuses_cmd_5_while_preparing(live_hover_planner):
    hover = live_hover_planner
    hover.node._prepare_in_hover_locked(hover.now)
    hover.node._fsm_cb(SimpleNamespace(data=5))
    hover.solve_queued()
    assert hover.node.mission_start_time is None
    assert not hover.queued
    assert hover.warnings == [
        'No valid prepared grasp plan (pre-solve in progress). Return to cmd 3 and wait for plan_ready.'
    ]


def test_moving_mocap_target_does_not_prepare_in_hover(live_hover_planner):
    hover = live_hover_planner
    hover.node.target_vel[0] = .081
    hover.node._prepare_in_hover_locked(hover.now)
    assert hover.node._hover_since is None
    assert not hover.queued


def test_live_hover_waits_out_vehicle_velocity_jitter(live_hover_planner):
    hover = live_hover_planner
    hover_since = hover.node._hover_since
    hover.node.vel[0] = .06
    hover.node._prepare_in_hover_locked(hover.now)
    assert hover.node._hover_since == hover_since
    assert not hover.queued
    hover.node.vel[0] = .049
    hover.node._prepare_in_hover_locked(hover.now)
    assert len(hover.queued) == 1


@pytest.fixture
def nokov_real_box_profile():
    profile = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_nokov_grasp.yaml').read_text())
    planner = PlannerConfig(**{field.name: profile[field.name] for field in fields(PlannerConfig)
                               if field.name in profile})
    actuator = ActuatorConfig(**{field.name: profile['actuator'][field.name] for field in fields(ActuatorConfig)
                                 if field.name in profile['actuator']})
    return profile, planner, actuator


def test_nokov_real_box_solves_high_speed_grasp_and_delivery(nokov_real_box_profile):
    _, planner, actuator = nokov_real_box_profile
    assert planner.grasp_speed_m_s == 1.15
    assert 1.38 <= planner.approach_speed_limit_m_s <= 1.42
    assert planner.transfer_speed_limit_m_s == 1.15
    assert planner.transfer_acceleration_limit_m_s2 == 1.60
    assert .68 <= planner.lift_through_speed_m_s <= .74
    assert actuator.preclosure_lead_s == .135
    assert actuator.fast_close_delta_m == .120
    assert planner.mocap_min_clamp_delta_m == .130

    runtime = PlannerRuntime(planner, actuator)
    start, center, goal = [0., 0., 1.40], [1.65, .12, 1.045], [3.15, .12, 1.425]
    mission = runtime.plan(start, np.zeros(3), center, 0., goal,
                           initial_yaw=0., enforce_calibration=True)

    assert mission.loaded_mode == 'joint'
    assert mission.end_time > mission.transfer_time == mission.firm_time > mission.grasp_time > 0.
    for constraint in runtime.CRITICAL_VIOLATION_LIMITS:
        assert mission.pickup.constraint_violations[constraint] < 1e-3, constraint
    assert mission.sample(mission.grasp_time)[1][0] == pytest.approx(planner.grasp_speed_m_s, abs=.065)
    assert mission.sample(mission.firm_time)[1][0] >= planner.lift_through_speed_m_s - 1e-5
    _, departure_velocity, _ = mission.transfer.sample_many(np.linspace(0., mission.transfer.knots[1], 101))
    assert np.min(departure_velocity[:, 0]) >= -1e-8
    _, transfer_velocity, transfer_accel = mission.transfer.sample_many(np.linspace(0., mission.transfer.knots[-1], 201))
    assert np.max(np.linalg.norm(transfer_velocity, axis=1)) <= planner.transfer_speed_limit_m_s + 1e-7
    assert np.max(np.linalg.norm(transfer_accel, axis=1)) <= planner.transfer_acceleration_limit_m_s2 + 1e-7
    np.testing.assert_allclose(mission.sample(mission.end_time)[0], goal, atol=1e-8)

    _, before_lead = runtime.sample_step(mission.grasp_time - .145)
    _, during_lead = runtime.sample_step(mission.grasp_time - .10)
    assert before_lead.phase_cmd == 'OPEN'
    assert during_lead.phase_cmd == 'CLOSE'


def test_nokov_003218_grasp_plan_accepts_full_axial_speed_margin(nokov_real_box_profile):
    profile, planner, actuator = nokov_real_box_profile
    runtime = PlannerRuntime(planner, actuator)
    # Vehicle and target poses at FSM command 5 in the 003218 bag.
    center = np.array([.79397681, -.18030376, 1.02427060])
    goal = np.array(profile['delivery_goal_m'])
    goal[:2] += center[:2]
    yaw = 3.13682762 - math.pi
    mission = runtime.plan([-.90619004, -.16909328, 1.37583208],
                           [-.01718562, .02128908, -.00425588], center, yaw, goal,
                           initial_yaw=.00371578, enforce_calibration=True)
    assert mission.loaded_mode == 'joint'
    rotation = flat_rotation(np.zeros(3), yaw)
    kin = runtime.actuator.kinematics
    pos = mission.contact_center - rotation @ kin.tip_center_body(mission.open_delta)
    for axial_speed, expected in ((1.45, True), (1.451, False)):
        in_window, _, local_velocity = check_dynamic_grasp_window(
            mission, pos, axial_speed * rotation[:, 0], rotation, mission.open_delta, kin,
            contact_speed_m_s=planner.grasp_speed_m_s,
        )
        assert local_velocity[0] == pytest.approx(axial_speed)
        assert in_window is expected


@pytest.mark.parametrize(('contact_speed', 'axial_speed', 'entry'), [
    (.40, .40, -.095),
    (.55, .55, -.095),
    (1.00, 1.00, -.1535),
    (1.00, 1.15, -.173),
    (1.15, 1.04, -.173),
    (1.15, 1.40, -.175),
])
def test_dynamic_grasp_window_expands_entrance_with_speed(contact_speed, axial_speed, entry):
    mission = SimpleNamespace(yaw=0., contact_center=np.zeros(3))
    kin = ActuatorInterface().kinematics
    at_contact = -kin.tip_center_body(0.)
    for dx, expected in ((entry - .001, False), (entry + .001, True),
                         (-.12, axial_speed > .55), (.046, False)):
        accepted, _, _ = check_dynamic_grasp_window(
            mission, at_contact + [dx, 0., 0.], [axial_speed, 0., 0.], np.eye(3), 0., kin,
            contact_speed_m_s=contact_speed,
        )
        assert accepted is expected


def test_nokov_real_box_profile_preserves_contact_speed_for_late_window_entry(nokov_real_box_profile):
    profile, planner, actuator = nokov_real_box_profile
    assert planner.grasp_confirm_mode == 'mocap_carry'
    runtime = PlannerRuntime(replace(planner, grasp_confirm_mode='current'), actuator)
    center = np.array([.82, -.07, 1.005])
    start = np.array([-.35, 0., 1.4])
    velocity = np.zeros(3)
    assert planner.table_height_m == .96
    assert center[2] == pytest.approx(planner.table_height_m + planner.box_half_size_m[2])
    assert profile['symmetric_target_yaw'] is True
    assert profile['delivery_goal_relative_to_target'] is True
    assert profile['delivery_goal_use_world_z'] is True
    np.testing.assert_allclose(profile['delivery_goal_m'], [1.5, 0., 1.425])
    (target, yaw, goal), _ = _queue_planner_target(
        _start_state=lambda: (start, velocity, 0., 0., 0.),
        target_center=center, target_yaw=profile['target_yaw_rad'],
        symmetric_target_yaw=profile['symmetric_target_yaw'],
        delivery_goal=np.asarray(profile['delivery_goal_m']),
        delivery_goal_relative_to_target=profile['delivery_goal_relative_to_target'],
        delivery_goal_use_world_z=profile['delivery_goal_use_world_z'],
    )
    np.testing.assert_allclose(goal, [2.32, -.07, 1.425])
    hover_goal = goal.copy()
    hover_goal[2] = start[2]
    with pytest.raises(ValueError, match='Delivery goal lies outside the loaded flight envelope'):
        runtime.plan(start, velocity, target, yaw, hover_goal, initial_yaw=0., enforce_calibration=True)
    mission = runtime.plan(start, velocity, target, yaw, goal, initial_yaw=0., enforce_calibration=True)
    assert mission.loaded_mode == 'joint'
    assert mission.end_time > mission.transfer_time > mission.grasp_time > 0.
    firm = mission.transfer(0.)[0]
    departure = mission.transfer(mission.transfer.knots[1])[0]
    assert departure[0] - firm[0] == pytest.approx(planner.loaded_departure_forward_m)
    np.testing.assert_allclose(mission.sample(mission.end_time)[0], goal, atol=1.e-8)

    # The flight bag entered the window 420 ms late, after nominal firm time.
    axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
    side = np.array([-axis[1], axis[0], 0.])
    quat = [0., 0., math.sin(yaw / 2.), math.cos(yaw / 2.)]
    tip = runtime.actuator.kinematics.tip_center_body(mission.open_delta)
    body_at_target = mission.contact_center - tip[0] * axis - tip[1] * side - [0., 0., tip[2]]
    late_time = mission.grasp_time + .42
    assert late_time > mission.firm_time

    contact_speed = planner.grasp_speed_m_s

    def step(elapsed, position, **kwargs):
        return runtime.step_closed_loop(
            elapsed_s=elapsed, pos_world=position, vel_world=axis * contact_speed, quat_xyzw=quat,
            measured_delta_m=mission.open_delta, **kwargs,
        )

    approach, horizon_approach, act = step(late_time - .02, body_at_target - .23 * axis)
    assert approach['phase'] == 'approach'
    assert act.phase_cmd == 'OPEN'
    assert approach['velocity'] @ axis == pytest.approx(planner.grasp_speed_m_s, abs=.08)

    entry_position = body_at_target - .020 * axis - .008 * side
    entry, horizon, act = step(late_time, entry_position)
    assert entry['phase'] == 'closing'
    assert act.phase_cmd == 'CLOSE'
    assert act.delta_target_m == pytest.approx(mission.sample_winch(mission.firm_time)[0])
    np.testing.assert_allclose(horizon_approach, horizon)
    assert entry['velocity'] @ axis == pytest.approx(planner.grasp_speed_m_s, abs=.08)
    for i, row in enumerate(horizon):
        p, v, a, yaw_ref, yaw_rate = mission.execution_sample(
            mission.grasp_time + i * HORIZON_DT, lift_allowed=False,
        )
        np.testing.assert_allclose(row, np.r_[p, v, a, yaw_ref, yaw_rate])

    # Retain forward reference through a 60 ms confirmation hold and stop at firm if still unconfirmed.
    contact_position = entry_position + .06 * contact_speed * axis
    closing, _, _ = step(late_time + .06, contact_position)
    assert closing['phase'] == 'closing'
    planned_velocity = mission.execution_sample(mission.grasp_time + .06, lift_allowed=False)[1]
    np.testing.assert_allclose(closing['velocity'], planned_velocity, atol=1e-10)
    assert closing['velocity'] @ axis >= planner.lift_through_speed_m_s
    waiting, _, _ = step(late_time + mission.firm_time - mission.grasp_time + .01, entry_position)
    assert waiting['phase'] == 'contact_confirm'
    np.testing.assert_array_equal(waiting['velocity'], np.zeros(3))

    timeout, horizon, act = step(mission.firm_time + planner.closure_timeout_s + .01, entry_position)
    assert timeout['fail_reason'] == 'grasp_confirmation_timeout'
    assert act.phase_cmd == 'STOP'
    np.testing.assert_allclose(horizon[:, :3], np.broadcast_to(entry_position, (HORIZON_POINTS, 3)))
    np.testing.assert_array_equal(horizon[:, 3:9], np.zeros((HORIZON_POINTS, 6)))

    runtime.reset_execution_state()
    runtime.exec_phase = 'approach'
    missed, _, act = step(mission.grasp_time + planner.miss_window_timeout_s + .01, entry_position)
    assert missed['fail_reason'] == 'missed_grasp_window'
    assert act.phase_cmd == 'STOP'

    runtime.reset_execution_state()
    runtime.exec_phase = 'approach'
    step(late_time, entry_position)
    lifted, horizon, act = step(late_time + .06, contact_position, grasp_confirmed=True)
    assert lifted['phase'] == 'lift'
    assert lifted['loaded'] and act.phase_cmd == 'HOLD'
    np.testing.assert_allclose(horizon[0, :3], contact_position)
    np.testing.assert_allclose(horizon[0, 3:6], contact_speed * axis)


def test_nokov_plan_keeps_forward_speed_at_lift_handoff_from_bag_start(nokov_real_box_profile):
    profile, planner, actuator = nokov_real_box_profile
    runtime = PlannerRuntime(planner, actuator)
    # Nokov odometry and box pose at mission activation in the 191428 bag.
    center = np.array([1.65830, .11972, 1.04269])
    goal = np.array(profile['delivery_goal_m'])
    goal[:2] += center[:2]
    yaw = .028183
    axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
    mission = runtime.plan(
        [.20006, .04747, 1.36789], [.01069, -.00550, -.00664],
        center, yaw, goal,
        initial_yaw=.014553, enforce_calibration=True,
    )
    assert mission.loaded_mode == 'joint'
    assert .55 <= planner.lift_through_speed_m_s <= planner.grasp_speed_m_s
    assert mission.sample(mission.firm_time)[1] @ axis >= planner.lift_through_speed_m_s - 1e-5
    forward_speeds = [mission.sample(t)[1] @ axis
                      for t in np.linspace(mission.grasp_time, mission.firm_time + .20, 25)]
    assert min(forward_speeds) >= .50


@pytest.mark.parametrize('box_z', [1.028, 1.031])
def test_nokov_230520_bag_certifies_nonreversing_loaded_departure(nokov_real_box_profile, box_z):
    profile, planner, actuator = nokov_real_box_profile
    start = np.array([-.768, -.122, 1.384])
    # Odometry and target heading from the bag's hover pre-solve.
    velocity = np.array([.029858, -.021943, .001528])
    initial_yaw = -.00859936
    (center, yaw, goal), _ = _queue_planner_target(
        _start_state=lambda: (start, velocity, initial_yaw, 0., 0.),
        target_center=np.array([1.189, -.114, box_z]), target_yaw=3.03931311,
        symmetric_target_yaw=profile['symmetric_target_yaw'],
        delivery_goal=np.asarray(profile['delivery_goal_m']),
        delivery_goal_relative_to_target=profile['delivery_goal_relative_to_target'],
        delivery_goal_use_world_z=profile['delivery_goal_use_world_z'],
    )
    np.testing.assert_allclose(goal, [2.689, -.114, 1.425])
    runtime = PlannerRuntime(planner, actuator)
    mission = runtime.plan(start, velocity, center, yaw, goal,
                           initial_yaw=initial_yaw, enforce_calibration=True)

    assert mission.loaded_mode == 'joint'
    assert mission.end_time > mission.transfer_time == mission.firm_time > mission.grasp_time > 0.
    for constraint in runtime.CRITICAL_VIOLATION_LIMITS:
        assert mission.pickup.constraint_violations[constraint] < 1e-3, constraint
    axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
    assert mission.sample(mission.firm_time)[1] @ axis >= planner.lift_through_speed_m_s - 1e-5
    departure_time = mission.transfer.knots[1]
    departure_start = mission.transfer(0.)[0]
    departure_end = mission.transfer(departure_time)[0]
    assert (departure_end - departure_start) @ axis == pytest.approx(planner.loaded_departure_forward_m)
    _, departure_velocity, _ = mission.transfer.sample_many(np.linspace(0., departure_time, 101))
    assert np.min(departure_velocity @ axis) >= -1e-8
    np.testing.assert_allclose(mission.sample(mission.end_time)[0], goal, atol=1e-8)


def test_nokov_tip_depth_lowers_contact_and_centers_window(nokov_real_box_profile):
    _, planner, actuator = nokov_real_box_profile
    assert PlannerConfig().tip_depth_m == 0.
    assert planner.tip_depth_m == .020
    # MAVROS and target poses at mission activation in the 234413 bag.
    start = [-.61154926, -.09734995, 1.40315855]
    velocity = [-.01091821, .00477981, .00860157]
    center = np.array([1.18833193, -.11344861, 1.03017363])
    goal = [2.68833193, -.11344861, 1.425]
    yaw = 3.02985424 - math.pi

    contact = []
    for depth in (0., planner.tip_depth_m):
        runtime = PlannerRuntime(replace(planner, tip_depth_m=depth), actuator)
        mission = runtime.plan(start, velocity, center, yaw, goal,
                               initial_yaw=.01230901, enforce_calibration=True)
        assert mission.loaded_mode == 'joint'
        np.testing.assert_allclose(mission.grasp_center, center)
        np.testing.assert_allclose(mission.contact_center, center - [0., 0., depth])
        position, speed, acceleration, heading, _ = mission.sample(mission.grasp_time)
        rotation = flat_rotation(acceleration, heading)
        delta, _ = mission.sample_winch(mission.grasp_time)
        kinematics = runtime.actuator.kinematics
        tip = position + rotation @ kinematics.tip_center_body(delta)
        contact.append((position[2], tip[2]))

    assert np.subtract(contact[0], contact[1]) == pytest.approx([.020, .020], abs=.003)
    accepted, local_position, _ = check_dynamic_grasp_window(
        mission, position, speed, rotation, delta, kinematics, contact_speed_m_s=planner.grasp_speed_m_s,
    )
    assert accepted
    assert abs(local_position[2]) < .012
    centered_position = position - [0., 0., local_position[2]]
    for height, expected in ((-.049, False), (-.047, True), (.047, True), (.049, False)):
        accepted, local_position, _ = check_dynamic_grasp_window(
            mission, centered_position + [0., 0., height], speed, rotation, delta, kinematics,
            contact_speed_m_s=planner.grasp_speed_m_s,
        )
        assert accepted is expected
        assert local_position[2] == pytest.approx(height)


@pytest.mark.parametrize('mode', ['velocity', 'position'])
def test_unconfirmed_close_holds_firm_target_for_both_command_modes(mode):
    actuator = ActuatorInterface(ActuatorConfig(command_mode=mode))
    mission = SimpleNamespace(
        open_delta=.05,
        firm_time=2.95,
        sample_winch=lambda t: (.1012, .1) if t <= 2.95 else (.0971, -.03),
    )
    for elapsed in (3.15, 3.42, 3.57):
        for actual_delta in (.0975, .1052):
            close = actuator.compute_command(mission, elapsed, actual_delta, clamping=True)
            assert close.phase_cmd == 'CLOSE'
            assert close.delta_target_m == pytest.approx(.1012)
            assert close.delta_dot_m_s >= 0.
            if actual_delta > close.delta_target_m:
                assert close.delta_dot_m_s == 0.


def test_velocity_pregrasp_brakes_before_limit_and_corrects_overshoot():
    actuator = ActuatorInterface()
    mission = SimpleNamespace(
        open_delta=.05, firm_time=.20, sample_winch=lambda t: (.045, .23) if t < .02 else (.06, .23),
    )

    braking = actuator.compute_command(mission, 0., .04, clamping=False)
    assert braking.phase_cmd == 'OPEN'
    assert braking.delta_target_m == .045
    assert braking.delta_dot_m_s == pytest.approx(.10)

    at_limit = actuator.compute_command(mission, .1, .05, clamping=False)
    assert at_limit.delta_target_m == .05
    assert at_limit.delta_dot_m_s == 0.

    overshoot = actuator.compute_command(mission, .1, .0575, clamping=False)
    assert overshoot.delta_dot_m_s == pytest.approx(-.06)

    closing = actuator.compute_command(mission, 0., .05, clamping=True)
    assert closing.phase_cmd == 'CLOSE'
    assert closing.delta_target_m > mission.open_delta
    assert closing.delta_dot_m_s > 0.


@pytest.fixture(params=['235315', '001439'])
def nokov_high_speed_mission(nokov_real_box_profile, request):
    _, planner, actuator = nokov_real_box_profile
    runtime = PlannerRuntime(planner, actuator)
    # Last hover pre-solve input from each bag.
    if request.param == '235315':
        start = [-.75875664, -.14117409, 1.38873231]
        velocity = [-.04268890, -.00666050, .00037838]
        box = np.array([.90131031, -.16943799, 1.02523311])
        yaw, initial_yaw = 3.10865201 - math.pi, .00466285
    else:
        start = [-.95661414, -.12239223, 1.40261781]
        velocity = [-.00327779, -.041102875, .00193607]
        box = np.array([.85040189, -.16500184, 1.02455123])
        yaw, initial_yaw = -3.09733158 + math.pi, .00913311
    axis = np.array([math.cos(yaw), math.sin(yaw), 0.])
    mission = runtime.plan(
        start, velocity, box, yaw, [box[0] + 1.50, box[1], 1.425], initial_yaw=initial_yaw,
        enforce_calibration=True,
    )
    rotation = flat_rotation(np.zeros(3), yaw)
    quat = [0., 0., math.sin(yaw / 2.), math.cos(yaw / 2.)]

    def step(t, delta, *, outside_window=False, position=None, speed=.95):
        if position is None:
            tip = rotation @ runtime.actuator.kinematics.tip_center_body(delta)
            position = mission.contact_center - tip - (.23 if outside_window else .02) * axis
        return runtime.step_closed_loop(
            elapsed_s=t, pos_world=position, vel_world=speed * axis, quat_xyzw=quat,
            measured_delta_m=delta, box_pos_world=box,
        )

    return runtime, mission, axis, step


def test_nokov_high_speed_uses_shorter_entry_and_fast_close_stroke(nokov_high_speed_mission):
    runtime, mission, axis, step = nokov_high_speed_mission
    delta = mission.open_delta
    tip = flat_rotation(np.zeros(3), mission.yaw) @ runtime.actuator.kinematics.tip_center_body(delta)
    at_contact = mission.contact_center - tip

    for t, dx in ((-.43, -.16), (-.38, -.231), (-.37, -.18)):
        cmd, _, act = step(mission.grasp_time + t, delta, position=at_contact + dx * axis, speed=1.04)
        assert cmd['phase'] == 'approach' and act.phase_cmd == 'OPEN'

    cmd, _, act = step(mission.grasp_time - .36, delta, position=at_contact - .16 * axis, speed=1.04)
    assert cmd['phase'] == 'closing' and act.phase_cmd == 'CLOSE'
    assert act.delta_target_m == pytest.approx(runtime.actuator.config.fast_close_delta_m)
    assert act.delta_dot_m_s == pytest.approx(runtime.actuator.config.v_max_m_s)


def test_nokov_mocap_carry_keeps_continuous_horizon_through_confirmation(nokov_high_speed_mission):
    runtime, mission, axis, step = nokov_high_speed_mission
    actuator_fast_close = runtime.actuator.config.fast_close_delta_m
    entry_delay = .05
    closing = mission.grasp_time + entry_delay
    confirming = mission.firm_time + entry_delay + .005
    clamp_reached = confirming + .025
    lift = clamp_reached + runtime.cfg.mocap_close_hold_s + .005
    firm_z = mission.sample(mission.firm_time)[0][2]

    steps = [
        (mission.grasp_time - .20, 'approach', mission.open_delta),
        (closing - .01, 'approach', mission.open_delta),
        (closing, 'closing', mission.open_delta),
        (confirming - .02, 'closing', .096),
        (confirming, 'contact_confirm', .129),
        (clamp_reached, 'contact_confirm', .130),
        (lift - .02, 'contact_confirm', .148),
        (lift, 'lift', .148),
        (lift + .02, 'lift', .148),
        (lift + runtime.cfg.mocap_lift_grace_s - .01, 'lift', .148),
    ]
    for t, phase, delta in steps:
        # A lagging velocity measurement at confirmation must not reset the planned reference.
        cmd, horizon, act = step(t, delta, outside_window=phase == 'approach',
                                 speed=.16 if phase == 'lift' else .95)
        assert cmd['phase'] == phase
        assert not cmd['loaded']
        assert act.phase_cmd == {'approach': 'OPEN', 'closing': 'CLOSE',
                                 'contact_confirm': 'CLOSE', 'lift': 'HOLD'}[phase]
        anchor = min(t, mission.grasp_time) if phase == 'approach' else t - entry_delay
        times = anchor + np.arange(HORIZON_POINTS) * HORIZON_DT
        expected = np.array([np.hstack(mission.sample(i)) for i in times])
        horizontal = [0, 1, 3, 4, 6, 7, 9, 10]
        vertical = [2, 5, 8]
        np.testing.assert_allclose(horizon[:, horizontal], expected[:, horizontal], atol=1.e-9)
        if phase != 'lift':
            after_firm = times >= mission.firm_time
            np.testing.assert_allclose(horizon[~after_firm], expected[~after_firm], atol=1.e-9)
            flat = horizon[after_firm][:, vertical]
            np.testing.assert_allclose(flat, np.broadcast_to([firm_z, 0., 0.], flat.shape), atol=1.e-9)
        if phase in ('closing', 'contact_confirm') and delta < actuator_fast_close:
            assert act.delta_target_m == pytest.approx(actuator_fast_close)
            assert act.delta_dot_m_s == pytest.approx(.65)
        if t == confirming:
            assert runtime.mocap_clamp_since_s is None
        if t == clamp_reached:
            assert runtime.mocap_clamp_since_s == pytest.approx(t)
        if t == lift:
            np.testing.assert_allclose(horizon[0, vertical], [firm_z, 0., 0.], atol=1.e-9)
            assert horizon[-1, 2] > firm_z
        np.testing.assert_allclose(cmd['velocity'], horizon[0, 3:6])
        assert np.min(horizon[:, 3:6] @ axis) >= .55

    duration = runtime.LIFT_BRIDGE_DURATION_S
    endpoint = np.hstack(runtime.mocap_lift_z_bridge(duration))
    nominal = np.hstack(mission.sample(lift - entry_delay + duration))
    np.testing.assert_allclose(endpoint, nominal[vertical], atol=1.e-9)


def test_nokov_fast_close_empty_stroke_aborts_before_lift(nokov_high_speed_mission):
    runtime, mission, _, step = nokov_high_speed_mission
    step(mission.grasp_time, mission.open_delta)
    cmd, _, act = step(mission.firm_time, runtime.actuator.config.empty_close_delta_m)
    assert cmd['fail_reason'] == 'empty_stroke_limit_missed_object'
    assert cmd['phase'] == 'failed' and not cmd['loaded'] and act.phase_cmd == 'STOP'


def test_nokov_mocap_carry_stalled_claws_hold_then_timeout(nokov_high_speed_mission):
    runtime, mission, axis, step = nokov_high_speed_mission
    closing = mission.grasp_time + .05
    cmd, _, act = step(closing, 0.)
    assert cmd['phase'] == 'closing' and act.phase_cmd == 'CLOSE'
    grace_end = mission.firm_time + .05 + max(.22, runtime.cfg.mocap_close_hold_s + .10)
    cmd, horizon, act = step(grace_end - .01, 0.)
    assert cmd['phase'] == 'contact_confirm' and act.phase_cmd == 'CLOSE'
    assert np.min(horizon[:, 3:6] @ axis) >= .55

    hold_position = mission.sample(grace_end - .05)[0] - .08 * axis
    for t, position in ((grace_end + .01, hold_position),
                        (grace_end + .20, hold_position + .02 * axis)):
        cmd, horizon, act = step(t, 0., position=position)
        assert cmd['phase'] == 'contact_confirm' and act.phase_cmd == 'CLOSE'
        assert not cmd['loaded']
        np.testing.assert_allclose(horizon[:, :3], np.broadcast_to(hold_position, (HORIZON_POINTS, 3)))
        np.testing.assert_array_equal(horizon[:, 3:9], np.zeros((HORIZON_POINTS, 6)))
        np.testing.assert_array_equal(cmd['velocity'], np.zeros(3))

    cmd, horizon, act = step(mission.firm_time + runtime.cfg.closure_timeout_s + .01, 0.,
                             position=hold_position)
    assert cmd['phase'] == 'failed' and cmd['fail_reason'] == 'grasp_confirmation_timeout'
    assert act.phase_cmd == 'STOP' and not cmd['loaded']
    np.testing.assert_array_equal(horizon[:, 3:9], np.zeros((HORIZON_POINTS, 6)))


@pytest.fixture
def mocap_carry_mission():
    runtime = PlannerRuntime(
        PlannerConfig(grasp_confirm_mode='mocap_carry', mocap_close_hold_s=.30),
        ActuatorConfig(calibrated=True, delta_max_m=.1768, empty_close_delta_m=.1768,
                       v_max_m_s=.22, spool_radius_m=.012),
    )
    box = np.array([1.5, 0., .45])
    mission = runtime.plan([0., 0., 1.], [0., 0., 0.], box, 0., [2.6, 0., 1.])
    vehicle = box - runtime.actuator.kinematics.tip_center_body(mission.open_delta)
    held = box + [0., 0., .06]

    def step(t, target, *, position=None, **kwargs):
        return runtime.step_closed_loop(
            elapsed_s=t, pos_world=vehicle if position is None else position,
            vel_world=[.4, 0., 0.], quat_xyzw=[0., 0., 0., 1.],
            measured_delta_m=kwargs.pop('measured_delta_m', mission.open_delta),
            box_pos_world=target, **kwargs,
        )

    return SimpleNamespace(runtime=runtime, mission=mission, box=box, held=held, step=step, vehicle=vehicle)


def _start_mocap_carry_lift(case):
    rt, mission, step = case.runtime, case.mission, case.step
    cmd, _, act = step(mission.grasp_time, case.box, grasp_confirmed=True)
    assert cmd['phase'] == 'closing' and act.phase_cmd == 'CLOSE'
    assert not cmd['loaded']
    cmd, _, act = step(mission.firm_time + .01, case.box, grasp_confirmed=True)
    assert cmd['phase'] == 'contact_confirm' and act.phase_cmd == 'CLOSE'
    firm_delta = mission.sample_winch(mission.firm_time)[0] - .003
    reached_t = mission.firm_time + .02
    step(reached_t, case.box, measured_delta_m=firm_delta)
    lift_t = reached_t + rt.cfg.mocap_close_hold_s + .01
    cmd, _, act = step(lift_t - .02, case.box, measured_delta_m=firm_delta, grasp_confirmed=True)
    assert cmd['phase'] in ('closing', 'contact_confirm') and act.phase_cmd == 'CLOSE'
    cmd, _, act = step(lift_t, case.box, measured_delta_m=firm_delta, grasp_confirmed=False)
    assert cmd['phase'] == 'lift' and act.phase_cmd == 'HOLD'
    assert not cmd['loaded']
    return lift_t


def test_mocap_carry_confirms_lift_and_completes_delivery(mocap_carry_mission):
    case = mocap_carry_mission
    rt, mission, step = case.runtime, case.mission, case.step
    grace_end = _start_mocap_carry_lift(case) + rt.cfg.mocap_lift_grace_s
    preview_t = grace_end - .01
    cmd, horizon, act = step(preview_t, case.held)
    assert not cmd['loaded'] and act.phase_cmd == 'HOLD'
    np.testing.assert_allclose(horizon[-1], np.hstack(
        mission.sample(preview_t + (HORIZON_POINTS - 1) * HORIZON_DT + rt.time_shift_s),
    ))
    cmd, _, act = step(grace_end + .01, case.held, actuator_load_lost=True)
    assert cmd['loaded'] and act.phase_cmd == 'HOLD'
    transfer_t = max(grace_end + .02, mission.transfer_time - rt.time_shift_s + .01)
    cmd, _, act = step(transfer_t, case.held)
    assert cmd['phase'] == 'transfer' and act.phase_cmd == 'HOLD'
    cmd, _, act = step(mission.end_time - rt.time_shift_s + .01, case.held)
    assert cmd['phase'] == 'delivery_hold' and cmd['finished'] and act.phase_cmd == 'HOLD'


def test_mocap_carry_keeps_box_confirmed_through_delivery_height_dip(mocap_carry_mission):
    case = mocap_carry_mission
    rt, step = case.runtime, case.step
    check_t = _start_mocap_carry_lift(case) + rt.cfg.mocap_lift_grace_s + .01
    cmd, _, _ = step(check_t, case.held)
    assert cmd['loaded']
    delivery_t = case.mission.end_time - rt.time_shift_s + .01
    cmd, _, _ = step(delivery_t, case.held)
    assert cmd['phase'] == 'delivery_hold'

    box = case.box + [.03, 0., .02]
    for index, gap in enumerate((.41, .375, .395, .37)):
        drone = box + [.02, 0., gap]
        t = delivery_t + .01 + index * .08
        cmd, _, act = step(t, box, position=drone)
        assert cmd['phase'] == 'delivery_hold' and cmd['loaded'] and cmd['finished']
        assert act.phase_cmd == 'HOLD'
    assert rt.mocap_loss_since_s is None


@pytest.mark.parametrize('failure', ['never_rose', 'no_lift_pose', 'dropped', 'vertical_separation', 'detached'])
def test_mocap_carry_lost_box_debounces_then_hovers(mocap_carry_mission, failure):
    case = mocap_carry_mission
    rt, step = case.runtime, case.step
    check_t = _start_mocap_carry_lift(case) + rt.cfg.mocap_lift_grace_s + .01
    if failure not in ('never_rose', 'no_lift_pose'):
        cmd, _, _ = step(check_t, case.held)
        assert cmd['loaded']
        # A single dropout followed by fresh valid motion clears the debounce.
        step(check_t + .02, None)
        cmd, _, _ = step(check_t + .04, case.held)
        assert cmd['loaded']
        check_t += .06
    bad_box = {'never_rose': case.box, 'dropped': case.box, 'vertical_separation': case.held,
               'detached': case.held + [.25, 0., 0.], 'no_lift_pose': None}[failure]
    drone = (bad_box + [0., 0., .41] if failure in ('dropped', 'vertical_separation') else case.vehicle)
    cmd, _, act = step(check_t, bad_box, position=drone)
    assert cmd['phase'] != 'failed' and act.phase_cmd == 'HOLD'
    if failure == 'never_rose':
        # The actual lift preview ends while box-loss confirmation is pending.
        elapsed = rt.mocap_lift_started_s + rt.LIFT_BRIDGE_DURATION_S + .001
        cmd, horizon, _ = step(elapsed, bad_box, position=drone)
        assert cmd['phase'] == 'lift'
        np.testing.assert_array_equal(horizon[:, 3:9], np.zeros((HORIZON_POINTS, 6)))
    cmd, horizon, act = step(check_t + rt.cfg.mocap_loss_debounce_s + .01, bad_box, position=drone)
    assert cmd['phase'] == 'failed' and cmd['fail_reason'] == 'load_lost_in_flight'
    assert not cmd['loaded'] and act.phase_cmd == 'HOLD'
    np.testing.assert_allclose(horizon[:, :3], np.broadcast_to(drone, (HORIZON_POINTS, 3)))
    np.testing.assert_array_equal(horizon[:, 3:9], np.zeros((HORIZON_POINTS, 6)))


@pytest.mark.parametrize('phase', ['transfer', 'delivery_hold'])
@pytest.mark.parametrize('restored_pose', ['held', 'dropped', 'detached', 'empty_limit'])
def test_confirmed_mocap_carry_survives_dropout_and_checks_recovery(mocap_carry_mission, phase, restored_pose):
    case = mocap_carry_mission
    rt, mission, step = case.runtime, case.mission, case.step
    elapsed = _start_mocap_carry_lift(case) + rt.cfg.mocap_lift_grace_s + .01
    assert step(elapsed, case.held)[0]['loaded']
    if phase == 'delivery_hold':
        elapsed = mission.end_time - rt.time_shift_s + .01
        assert step(elapsed, case.held)[0]['phase'] == phase

    # The aircraft continues beyond the carry radius while the last box sample expires.
    for dt, dx in ((.05, .05), (.20, .16), (.40, .28)):
        drone = case.vehicle + [dx, 0., 0.]
        cmd, _, act = step(elapsed + dt, None, position=drone)
        assert cmd['phase'] == phase and cmd['loaded'] and act.phase_cmd == 'HOLD'

    target = {'held': case.held + [.28, 0., 0.], 'dropped': drone - [0., 0., .50],
              'detached': case.held, 'empty_limit': None}[restored_pose]
    cmd, _, act = step(elapsed + .42, target, position=drone,
                       actuator_empty_limit=restored_pose == 'empty_limit')
    if restored_pose == 'held':
        assert cmd['phase'] == phase and cmd['loaded'] and act.phase_cmd == 'HOLD'
    else:
        assert cmd['phase'] == 'failed' and not cmd['loaded']
        assert cmd['fail_reason'] == ('empty_stroke_limit_missed_object' if restored_pose == 'empty_limit'
                                      else 'load_lost_in_flight')


@pytest.mark.parametrize('after_lift', [False, True])
def test_mocap_carry_rejects_empty_stroke(mocap_carry_mission, after_lift):
    case = mocap_carry_mission
    if after_lift:
        elapsed = _start_mocap_carry_lift(case) + .01
    else:
        elapsed = case.mission.grasp_time + .02
        case.step(case.mission.grasp_time, case.box)
    cmd, _, act = case.step(elapsed, case.box, measured_delta_m=.1768, actuator_empty_limit=not after_lift)
    assert cmd['phase'] == 'failed' and cmd['fail_reason'] == 'empty_stroke_limit_missed_object'
    assert not cmd['loaded'] and act.phase_cmd == 'STOP'


def test_closed_loop_grasp_state_machine_confirmation_miss_and_drop():
    p_cfg = PlannerConfig(
        vehicle_mass_kg=1.875,
        payload_mass_kg=0.30,
        grasp_speed_m_s=0.40,
        require_grasp_confirmation=True,
        grasp_confirm_mode='current',
        miss_window_timeout_s=0.40,
        closure_timeout_s=0.50,
    )
    a_cfg = ActuatorConfig(
        calibrated=True,
        delta_max_m=0.1768,
        empty_close_delta_m=0.1768,
        v_max_m_s=0.22,
        spool_radius_m=0.012,
    )
    rt = PlannerRuntime(p_cfg, a_cfg)
    mission = rt.plan(
        start_pos=[0.0, 0.0, 1.0],
        start_vel=[0.0, 0.0, 0.0],
        box_center=[1.5, 0.0, 0.45],
        box_yaw=0.0,
        delivery_goal=[2.6, 0.0, 1.0],
        initial_yaw=0.0,
        enforce_calibration=True,
    )

    # At contact instant along nominal state -> enters 'closing', lift NOT yet allowed
    p_c, v_c, _, _, _ = mission.execution_sample(mission.grasp_time, lift_allowed=False)
    cmd, horizon_pre, act = rt.step_closed_loop(
        elapsed_s=mission.grasp_time,
        pos_world=p_c,
        vel_world=v_c,
        quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        measured_delta_m=mission.open_delta,
        grasp_confirmed=False,
    )
    assert cmd['phase'] == 'closing'
    assert not cmd['loaded']
    assert act.phase_cmd == 'CLOSE'

    # Past firm_time WITHOUT confirmation -> stays in contact_confirm with zero-velocity hold at firm point
    p_f, v_f, _, _, _ = mission.execution_sample(mission.firm_time + 0.1, lift_allowed=False)
    cmd_wait, horizon_wait, _ = rt.step_closed_loop(
        elapsed_s=mission.firm_time + 0.1,
        pos_world=p_f,
        vel_world=v_f,
        quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        measured_delta_m=0.145,
        grasp_confirmed=False,
    )
    assert cmd_wait['phase'] == 'contact_confirm'
    assert not cmd_wait['loaded']
    assert np.allclose(horizon_wait[-1, 3:6], 0.0)  # No premature lift leaked into 9-point horizon!

    # Current feedback confirms grasp -> smooth C2 lift bridge + HOLD mode
    cmd_lift, horizon_lift, act_lift = rt.step_closed_loop(
        elapsed_s=mission.firm_time + 0.15,
        pos_world=p_f,
        vel_world=v_f,
        quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        measured_delta_m=0.150,
        grasp_confirmed=True,
    )
    assert cmd_lift['phase'] == 'lift'
    assert cmd_lift['loaded']
    assert act_lift.phase_cmd == 'HOLD'
    assert horizon_lift[-1, 2] > horizon_lift[0, 2]  # Smooth climb now active in horizon

    # Mid-air load drop -> immediate fail-safe hold
    cmd_drop, _, act_drop = rt.step_closed_loop(
        elapsed_s=mission.firm_time + 0.60,
        pos_world=cmd_lift['position'],
        vel_world=[0.3, 0.0, 0.2],
        quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        measured_delta_m=0.175,
        grasp_confirmed=False,
        actuator_load_lost=True,
    )
    assert cmd_drop['phase'] == 'failed'
    assert cmd_drop['fail_reason'] == 'load_lost_in_flight'
    assert not cmd_drop['loaded']
    assert act_drop.phase_cmd == 'STOP'

    # Empty-stroke end-stop stall -> rejected as missed object, never lifts!
    rt2 = PlannerRuntime(p_cfg, a_cfg)
    m2 = rt2.plan([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], [1.5, 0.0, 0.45], 0.0, [2.6, 0.0, 1.0], enforce_calibration=True)
    p2, v2, _, _, _ = m2.execution_sample(m2.grasp_time, lift_allowed=False)
    rt2.step_closed_loop(
        elapsed_s=m2.grasp_time, pos_world=p2, vel_world=v2,
        quat_xyzw=[0.0, 0.0, 0.0, 1.0], measured_delta_m=m2.open_delta,
    )
    cmd_empty, _, act_empty = rt2.step_closed_loop(
        elapsed_s=m2.grasp_time + 0.25, pos_world=p2, vel_world=v2,
        quat_xyzw=[0.0, 0.0, 0.0, 1.0], measured_delta_m=0.174,
        actuator_empty_limit=True,
    )
    assert cmd_empty['phase'] == 'failed'
    assert cmd_empty['fail_reason'] == 'empty_stroke_limit_missed_object'
    assert act_empty.phase_cmd == 'STOP'


def test_m2006_current_grasp_detector_spike_empty_confirm_and_drop():
    cfg = CurrentGraspConfig(
        startup_blanking_s=0.06,
        contact_current_thresh_amp=1.50,
        stall_speed_thresh_m_s=0.035,
        contact_delta_min_m=0.020,
        empty_close_delta_m=0.1768,
        empty_stroke_margin_m=0.008,
        confirm_hold_s=0.05,
        drop_current_thresh_amp=0.45,
        drop_confirm_s=0.10,
        max_close_current_raw=5000,
        hold_current_raw=2600,
    )
    det = M2006GraspDetector(cfg, direction=1)

    # 1) Fast startup acceleration spike (4.5 A, high closing speed 0.20 m/s) -> MUST NOT confirm!
    t = 0.0
    for _ in range(12):
        t += 0.01
        snap = det.update(stamp_s=t, current_raw=4500, delta_m=0.06, delta_dot_m_s=0.20, phase_cmd='CLOSE')
        assert not snap.confirmed
        assert snap.allowed_current_raw == 5000

    # 2) True object contact at delta=0.135 m (inside valid window), speed stalls to 0.005 m/s, current 2.8 A
    for _ in range(10):
        t += 0.01
        snap = det.update(stamp_s=t, current_raw=2800, delta_m=0.135, delta_dot_m_s=0.005, phase_cmd='CLOSE')
    assert snap.confirmed
    assert snap.state == M2006GraspDetector.STATE_CONFIRMED
    assert snap.allowed_current_raw == 2600  # Stepped down to safe continuous hold limit!

    # 3) Mid-air slip (current drops to 0.1 A for > drop_confirm_s) -> LOAD_LOST
    for _ in range(15):
        t += 0.01
        snap = det.update(stamp_s=t, current_raw=100, delta_m=0.175, delta_dot_m_s=0.0, phase_cmd='HOLD')
    assert snap.load_lost
    assert not snap.confirmed

    # 4) Empty grasp hitting mechanical end-stop at delta=0.175 m -> EMPTY_LIMIT, never CONFIRMED
    det_empty = M2006GraspDetector(cfg, direction=1)
    t = 0.0
    for _ in range(10):
        t += 0.01
        snap_e = det_empty.update(stamp_s=t, current_raw=600, delta_m=0.018 * (_ + 1), delta_dot_m_s=0.18, phase_cmd='CLOSE')
    for _ in range(10):
        t += 0.01
        snap_e = det_empty.update(stamp_s=t, current_raw=3500, delta_m=0.175, delta_dot_m_s=0.0, phase_cmd='CLOSE')
    assert snap_e.empty_limit
    assert not snap_e.confirmed
    assert snap_e.allowed_current_raw == 0

    # 5) SpoolMapper round-trip kinematics & end-stop homing zero-drift recovery check
    mapper = SpoolMapper(SpoolMappingConfig(
        calibrated=True, gear_ratio=36.0, spool_radius_m=0.015103,
        direction=1, delta_max_m=0.1768, empty_close_delta_m=0.1768, v_max_m_s=0.1768,
    ))
    rad = mapper.delta_to_output_rad(0.09)
    assert np.isclose(rad, 0.09 / 0.015103)
    rpm = mapper.delta_dot_to_output_rpm(0.15)
    assert np.isclose(mapper.motor_rpm_to_delta_dot_m_s(rpm * 36.0), 0.15)

    # Simulate power-on with +80 deg friction-stuck drift: close to endstop, anchor, unwind to true 0
    mapper.unwrapper.update(1000)  # initial drifted raw encoder
    mapper.unwrapper.total_counts = 420000  # reaches empty-close endstop from drifted start
    end_counts = mapper.delta_to_net_counts(0.1768)
    mapper.unwrapper.anchor_at_net_counts(end_counts)
    assert mapper.unwrapper.homed
    net_at_end = mapper.unwrapper.total_counts - mapper.unwrapper.zero_offset_counts
    assert np.isclose(mapper.counts_to_delta_m(net_at_end), 0.1768, atol=1e-5)


def test_m2006_fast_close_requires_continuous_stall():
    profile = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_nokov_grasp.yaml').read_text())
    actuator = profile['actuator']
    config = CurrentGraspConfig(
        **actuator['current_grasp'], empty_close_delta_m=actuator['empty_close_delta_m'],
    )
    detector = M2006GraspDetector(config)
    samples = [(0.65, 3900)] * 12 + [(0.01, 3000)] * 4 + [(0.20, 3900)] * 4
    samples += [(0.0, 3000)] * 6
    for tick, (speed, current) in enumerate(samples):
        snapshot = detector.update(
            stamp_s=tick * 0.01, current_raw=current, delta_m=0.08,
            delta_dot_m_s=speed, phase_cmd='CLOSE',
        )
        assert not snapshot.confirmed
        assert snapshot.allowed_current_raw == 8500

    snapshot = detector.update(
        stamp_s=(len(samples) + 1) * 0.01, current_raw=3000, delta_m=0.08,
        delta_dot_m_s=0.0, phase_cmd='CLOSE',
    )
    assert snapshot.confirmed
    assert snapshot.allowed_current_raw == 2600


def test_ctbr_residual_zero_torch_passthrough():
    ckpt = PKG_ROOT / 'config' / 'fixed_full_ctbr_ppo_vehicle1875_500g_v1_step16384.pt'
    profile = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_nokov_grasp.yaml').read_text())
    assert ckpt.is_file()

    common = dict(
        pos=[0.5, 0.0, 1.0],
        vel=[0.4, 0.0, 0.0],
        quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        gyro=[0.01, -0.02, 0.0],
        reference=(np.array([0.52, 0.0, 1.0]), np.array([0.4, 0.0, 0.0]),
                   np.zeros(3), 0.0, 0.0),
        loaded=True,
    )

    # Must succeed WITHOUT importing torch when enabled=False!
    rt_off = ResidualBridgeRuntime(ResidualBridgeConfig(
        checkpoint_path=str(ckpt), enabled=profile['enable_residual'],
    ))
    assert rt_off.predict is None
    th, rates, active = rt_off.step(
        baseline_throttle=0.47, baseline_rates=[0.1, -0.1, 0.05],
        armed=True, offboard=True, fsm_cmd=5, obs_age_s=0.01, **common,
    )
    assert not active and th == 0.47 and np.allclose(rates, [0.1, -0.1, 0.05])


def test_ctbr_residual_active_policy_bounds():
    pytest.importorskip('torch')
    ckpt = PKG_ROOT / 'config' / 'fixed_full_ctbr_ppo_vehicle1875_500g_v1_step16384.pt'
    profile = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_grasp.yaml').read_text())
    common = dict(
        pos=[0.5, 0.0, 1.0],
        vel=[0.4, 0.0, 0.0],
        quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        gyro=[0.01, -0.02, 0.0],
        reference=(np.array([0.52, 0.0, 1.0]), np.array([0.4, 0.0, 0.0]),
                   np.zeros(3), 0.0, 0.0),
        loaded=True,
    )
    rt_on = ResidualBridgeRuntime(ResidualBridgeConfig(
        checkpoint_path=str(ckpt), enabled=profile['enable_residual'],
        **{field.name: profile[field.name] for field in fields(ResidualBridgeConfig) if field.name in profile},
    ))
    th, rates, active = rt_on.step(
        baseline_throttle=0.47, baseline_rates=[0.1, -0.1, 0.05],
        armed=True, offboard=True, fsm_cmd=2, obs_age_s=0.01, **common,
    )
    assert not active and th == 0.47

    base_rates = np.array([0.1, -0.1, 0.05])
    th, rates, active = rt_on.step(
        baseline_throttle=0.47, baseline_rates=base_rates,
        armed=True, offboard=True, fsm_cmd=5, obs_age_s=0.01, **common,
    )
    assert active
    assert 0.05 <= th <= 0.90
    assert abs((th - 0.47) * rt_on.thr_to_acc) <= THRUST_LIMIT + 1e-6
    assert np.all(np.abs(rates - base_rates) <= RATE_LIMIT + 1e-6)
    assert np.all(np.abs(rates) <= 3.14 + 1e-6)


def test_ros1_configs_launch_and_python38_compatibility():
    cfg = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_grasp.yaml').read_text())
    assert cfg['vehicle_mass_kg'] == 1.875
    assert cfg['hover_thrust'] == 0.47
    assert 'localization_source' not in cfg
    assert len(cfg['estimator']['mocap_marker_to_body_xyz']) == 3
    assert cfg['mocap']['auto_align_on_startup'] is False
    assert cfg['actuator']['calibrated'] is True
    assert len(cfg['actuator']['current_grasp']['empty_baseline_deg_knots']) == 5
    for name in ('sim2real_grasp', 'sim2real_nokov_grasp', 'sim2real_nokov_empty_grasp'):
        profile = yaml.safe_load((PKG_ROOT / 'config' / f'{name}.yaml').read_text())
        assert profile['enable_residual'] is (name == 'sim2real_grasp')
        if name == 'sim2real_nokov_grasp':
            assert profile['nmpc_disable_xy_integral_on_track'] is False
            assert profile['nmpc_xy_integral_gain'] == 0.30
            assert profile['nmpc_model_roll_trim_deg'] == 0.0

    launches = {path: ET.parse(path).getroot() for path in SRC_ROOT.rglob('*.launch')}
    assert all(root.tag == 'launch' for root in launches.values())
    for path in (SIM2REAL_LAUNCH, SWARM_LAUNCH, ESTIMATOR_LAUNCH, LOCALIZATION_LAUNCH):
        assert launches[path].find("arg[@name='pose_source']").get('default') == '0'
        assert launches[path].find("arg[@name='localization_source']").get('default') == ''
    sim2real = launches[SIM2REAL_LAUNCH]
    assert sim2real.find("arg[@name='use_mocap_target']").get('default') == 'auto'
    assert sim2real.find("arg[@name='enable_residual']").get('default') == 'auto'
    assert sim2real.find("arg[@name='hover_altitude']").get('default') == '1.40'
    planner = sim2real.find(".//node[@type='grasp_planner_node.py']")
    assert planner.find("param[@name='hover_altitude']").get('value') == '$(arg hover_altitude)'
    controllers = list(sim2real.iterfind(".//node[@type='single_offboard_fsm']"))
    assert len(controllers) == 1
    assert controllers[0].find("param[@name='nmpc_hover_z']").get('value') == '$(arg hover_altitude)'
    assert controllers[0].find("param[@name='nmpc_ndob_enable']").get('value') == 'false'
    assert controllers[0].find("remap[@from='/mavros/setpoint_raw/attitude']").get('to') == '/fsm_ctrl/attitude_raw'
    assert launches[SWARM_LAUNCH].find("arg[@name='start_estimator']").get('default') == 'false'
    all_nodes = [elem.attrib.get('type') for elem in sim2real.iter('node')]
    assert 'mocap_target_bridge.py' in all_nodes
    assert 'm2006_actuator_node.py' in all_nodes
    assert 'grasp_planner_node.py' in all_nodes
    assert 'ctbr_residual_node.py' in all_nodes
    assert 'single_offboard_fsm' in all_nodes

    py_files = list((PKG_ROOT / 'scripts').glob('*.py')) + list((PKG_ROOT / 'src' / 'grab_sim2real').glob('*.py'))
    for path in py_files:
        py_compile.compile(str(path), doraise=True)
        source = path.read_text()
        tree_ast = ast.parse(source, filename=str(path))
        has_future_ann = any(
            isinstance(node, ast.ImportFrom)
            and node.module == '__future__'
            and any(alias.name == 'annotations' for alias in node.names)
            for node in tree_ast.body
        )
        # Every file using `X | Y` type annotations MUST declare `from __future__ import annotations` for ROS1 Python 3.8
        if '| None' in source and not has_future_ann:
            raise AssertionError(f'{path.name} uses PEP 604 union annotations without future annotations import')


def test_roslaunch_pose_source_routing(monkeypatch):
    roslaunch = pytest.importorskip('roslaunch')
    package_path = os.environ.get('ROS_PACKAGE_PATH')
    monkeypatch.setenv('ROS_PACKAGE_PATH', os.pathsep.join(filter(None, (str(SRC_ROOT), package_path))))
    estimator_config = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_grasp.yaml').read_text())['estimator']

    def load(path, *args):
        config = roslaunch.config.ROSLaunchConfig()
        roslaunch.xmlloader.XmlLoader().load(str(path), config, argv=list(args), verbose=False)
        return {node.name: node for node in config.nodes}, {key: param.value for key, param in config.params.items()}

    for args, source, alignment, vrpn in (
        ((), '0', False, True),
        (('pose_source:=1',), '1', None, False),
        (('pose_source:=1', 'use_mocap_target:=true'), '1', True, False),
        (('use_mocap_target:=false',), '0', None, True),
        (('pose_source:=1', 'localization_source:=mocap'), 'mocap', False, True),
        (('localization_source:=lidar', 'use_mocap_target:=true'), 'lidar', True, False),
        (('enable_vrpn:=false',), '0', False, False),
        (('pose_source:=1', 'enable_vrpn:=true'), '1', None, True),
    ):
        nodes, params = load(SIM2REAL_LAUNCH, *args)
        assert params['/px4_estimator/pose_source'] == source
        assert dict(nodes['px4_estimator'].remap_args)['~mocap_pose'] == '/vrpn_client_node/yyx/pose'
        assert params['/px4_estimator/estimator/mocap_to_world_xyz'] == estimator_config['mocap_to_world_xyz']
        assert params['/px4_estimator/estimator/mocap_marker_to_body_rpy_deg'] == estimator_config['mocap_marker_to_body_rpy_deg']
        assert ('vrpn_client_node' in nodes) is vrpn
        if vrpn:
            assert params['/vrpn_client_node/server'] == '192.168.1.15'
        assert ('mocap_target_bridge' in nodes) is (alignment is not None)
        if alignment is not None:
            assert params['/mocap_target_bridge/auto_align_on_startup'] is alignment
            assert '/mocap_target_bridge/mocap_target_topic' not in params
            assert params['/mocap_target_bridge/mocap/mocap_target_topic'] == '/vrpn_client_node/target_box/pose'

    nokov_grasp_profile = PKG_ROOT / 'config' / 'sim2real_nokov_grasp.yaml'
    nodes, params = load(SIM2REAL_LAUNCH, f'config_file:={nokov_grasp_profile}')
    assert params['/grasp_planner_node/symmetric_target_yaw'] is True
    assert params['/grasp_planner_node/grasp_confirm_mode'] == 'mocap_carry'
    assert params['/grasp_planner_node/tip_depth_m'] == .020
    assert params['/grasp_planner_node/mocap_carry_vertical_m'] == .38
    assert params['/grasp_planner_node/mocap_loss_vertical_m'] == .40
    assert params['/ctbr_residual_node/enable_residual'] is False
    assert '/ctbr_residual_node/enable_residual_override' not in params
    assert params['/single_offboard_fsm/nmpc_disable_xy_integral_on_track'] is False
    assert params['/single_offboard_fsm/nmpc_xy_integral_gain'] == 0.30
    assert params['/single_offboard_fsm/nmpc_xy_integral_limit'] == 0.10
    assert params['/single_offboard_fsm/nmpc_model_roll_trim_deg'] == 0.0
    assert '/mocap_target_bridge/mocap_target_topic' not in params
    assert params['/mocap_target_bridge/mocap/mocap_target_topic'] == '/vrpn_client_node/box/pose'
    nodes, params = load(
        SIM2REAL_LAUNCH,
        f'config_file:={nokov_grasp_profile}',
        'mocap_target_topic:=/vrpn_client_node/custom_box/pose',
    )
    assert params['/mocap_target_bridge/mocap_target_topic'] == '/vrpn_client_node/custom_box/pose'

    empty_profile = PKG_ROOT / 'config' / 'sim2real_nokov_empty_grasp.yaml'
    empty_config_arg = f'config_file:={empty_profile}'
    for args, enabled, override in (
        ((), True, None),
        (('enable_residual:=false',), True, False),
        ((empty_config_arg,), False, None),
        ((empty_config_arg, 'enable_residual:=true'), False, True),
    ):
        nodes, params = load(SIM2REAL_LAUNCH, *args)
        assert 'ctbr_residual_node' in nodes
        assert params['/ctbr_residual_node/enable_residual'] is enabled
        assert params.get('/ctbr_residual_node/enable_residual_override') is override
        assert params['/single_offboard_fsm/nmpc_ndob_enable'] is False
        assert dict(nodes['single_offboard_fsm'].remap_args)['/mavros/setpoint_raw/attitude'] == '/fsm_ctrl/attitude_raw'
        if not enabled:
            assert params['/single_offboard_fsm/nmpc_model_roll_trim_deg'] == 2.0
            assert params['/single_offboard_fsm/nmpc_Qposy'] == 100.0
            assert params['/single_offboard_fsm/nmpc_Qquatz'] == 12.0
            assert params['/grasp_planner_node/static_target_xy_from_takeoff'] is True
    nodes, params = load(SWARM_LAUNCH)
    assert 'px4_estimator' not in nodes
    assert params['/swarm_user_cmd/pose_source'] == '0'
    assert params['/swarm_user_cmd/mocap_vehicle_topic'] == '/vrpn_client_node/yyx/pose'
    nodes, params = load(SWARM_LAUNCH, 'start_estimator:=true')
    assert params['/px4_estimator/estimator/mocap_marker_to_body_rpy_deg'] == estimator_config['mocap_marker_to_body_rpy_deg']
    nodes, params = load(SWARM_LAUNCH, 'pose_source:=1', 'start_estimator:=true')
    assert len(nodes) == 2
    assert params['/swarm_user_cmd/pose_source'] == params['/px4_estimator/pose_source'] == '1'
    assert dict(nodes['px4_estimator'].remap_args)['~lidar_odom'] == '/aft_mapped_to_init'
    for path in (SWARM_LAUNCH, LOCALIZATION_LAUNCH, ESTIMATOR_LAUNCH):
        nodes, params = load(path, 'localization_source:=lidar')
        node = 'swarm_user_cmd' if path == SWARM_LAUNCH else 'px4_estimator'
        assert params[f'/{node}/pose_source'] == 'lidar'


def test_mocap_target_tracker_batch_alignment_velocity_and_reacquire():
    tracker = MocapTargetTracker(MocapTargetConfig(
        marker_to_box_offset_body_m=(0.0, 0.0, -0.04),
        ema_alpha=1.0,
        vel_ema_alpha=1.0,
        max_jump_m=0.25,
        reacquire_after_rejects=3,
        timeout_s=0.20,
    ))
    tracker.align_from_pose_batches(
        odom_positions=[[1.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        odom_yaws=[np.pi / 2.0, np.pi / 2.0],
        mocap_positions=[[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]],
        mocap_yaws=[0.0, 0.0],
    )
    pos, yaw, ok = tracker.update([1.0, 0.0, 0.49], [0.0, 0.0, 0.0, 1.0], stamp_s=1.0)
    assert ok
    assert np.allclose(pos, [1.0, 1.0, 0.45], atol=1e-6)
    assert np.isclose(yaw, np.pi / 2.0, atol=1e-6)

    # Small motion updates velocity estimate
    pos_next, _, ok_next = tracker.update([1.05, 0.0, 0.49], [0.0, 0.0, 0.0, 1.0], stamp_s=1.05)
    assert ok_next
    assert np.allclose(tracker.filtered_vel, [0.0, 1.0, 0.0], atol=1e-5)

    # Single spike > max_jump_m is rejected; 3 sustained samples at a new table placement re-acquire
    _, _, ok_spike = tracker.update([2.0, 0.0, 0.49], [0.0, 0.0, 0.0, 1.0], stamp_s=1.10)
    assert not ok_spike
    _, _, ok_s2 = tracker.update([2.0, 0.0, 0.49], [0.0, 0.0, 0.0, 1.0], stamp_s=1.15)
    assert not ok_s2
    pos_reacq, _, ok_s3 = tracker.update([2.0, 0.0, 0.49], [0.0, 0.0, 0.0, 1.0], stamp_s=1.20)
    assert ok_s3
    assert np.allclose(pos_reacq, [1.0, 2.0, 0.45], atol=1e-6)


def test_mocap_carry_tracker_does_not_refresh_exact_repeated_poses():
    tracker = MocapTargetTracker(MocapTargetConfig(timeout_s=.10, reject_repeated_pose=True))
    q = [0., 0., 0., 1.]
    _, _, accepted = tracker.update([0., 0., 1.], q, 1.)
    assert accepted
    filtered, _, accepted = tracker.update([.05, 0., 1.], q, 1.02)
    assert accepted and filtered[0] < .05

    for stamp in (1.02, 1.04, 1.14):
        repeated, _, accepted = tracker.update([.05, 0., 1.], q, stamp)
        assert not accepted
        np.testing.assert_array_equal(repeated, filtered)
    assert not tracker.is_fresh(1.14)
    _, _, accepted = tracker.update([.08, 0., 1.], q, 1.13)
    assert not accepted
    recovered, _, accepted = tracker.update([.10, 0., 1.], q, 1.15)
    assert accepted and tracker.is_fresh(1.15)
    np.testing.assert_array_equal(recovered, [.10, 0., 1.])
