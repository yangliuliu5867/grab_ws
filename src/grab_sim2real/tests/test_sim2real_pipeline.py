from __future__ import annotations

import ast
import os
import py_compile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
import yaml

from grab_sim2real.actuator_interface import ActuatorConfig
from grab_sim2real.ctbr_residual import RATE_LIMIT
from grab_sim2real.m2006_grasp_detector import (
    CurrentGraspConfig,
    M2006GraspDetector,
    SpoolMapper,
    SpoolMappingConfig,
)
from grab_sim2real.ros_bridge_core import (
    HORIZON_DT,
    HORIZON_POINTS,
    MocapTargetConfig,
    MocapTargetTracker,
    PlannerConfig,
    PlannerRuntime,
    ResidualBridgeConfig,
    ResidualBridgeRuntime,
)
from grab_sim2real.thrust_residual import THRUST_LIMIT

PKG_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PKG_ROOT.parent
SIM2REAL_LAUNCH = PKG_ROOT / 'launch' / 'sim2real_grasp.launch'
FSM_LAUNCH_DIR = SRC_ROOT / 'fsm_ctrl' / 'fsm_ctrl' / 'launch'
SWARM_LAUNCH = FSM_LAUNCH_DIR / 'swarm.launch'
ESTIMATOR_LAUNCH = FSM_LAUNCH_DIR / 'px4_estimator.launch'
LOCALIZATION_LAUNCH = SRC_ROOT / 'real_flight_bringup' / 'launch' / 'localization.launch'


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


def test_closed_loop_grasp_state_machine_confirmation_miss_and_drop():
    p_cfg = PlannerConfig(
        vehicle_mass_kg=1.875,
        payload_mass_kg=0.30,
        grasp_speed_m_s=0.40,
        require_grasp_confirmation=True,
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
    assert 'empty_stroke_limit' in cmd_empty['fail_reason']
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


def test_ctbr_residual_zero_torch_passthrough():
    ckpt = PKG_ROOT / 'config' / 'fixed_full_ctbr_ppo_vehicle1875_500g_v1_step16384.pt'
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
    rt_off = ResidualBridgeRuntime(ResidualBridgeConfig(checkpoint_path=str(ckpt), enabled=False))
    assert rt_off.predict is None
    th, rates, active = rt_off.step(
        baseline_throttle=0.47, baseline_rates=[0.1, -0.1, 0.05],
        armed=True, offboard=True, fsm_cmd=5, obs_age_s=0.01, **common,
    )
    assert not active and th == 0.47 and np.allclose(rates, [0.1, -0.1, 0.05])


def test_ctbr_residual_active_policy_bounds():
    pytest.importorskip('torch')
    ckpt = PKG_ROOT / 'config' / 'fixed_full_ctbr_ppo_vehicle1875_500g_v1_step16384.pt'
    common = dict(
        pos=[0.5, 0.0, 1.0],
        vel=[0.4, 0.0, 0.0],
        quat_xyzw=[0.0, 0.0, 0.0, 1.0],
        gyro=[0.01, -0.02, 0.0],
        reference=(np.array([0.52, 0.0, 1.0]), np.array([0.4, 0.0, 0.0]),
                   np.zeros(3), 0.0, 0.0),
        loaded=True,
    )
    rt_on = ResidualBridgeRuntime(ResidualBridgeConfig(checkpoint_path=str(ckpt), enabled=True))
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
    assert cfg['enable_residual'] is False

    launches = {path: ET.parse(path).getroot() for path in SRC_ROOT.rglob('*.launch')}
    assert all(root.tag == 'launch' for root in launches.values())
    for path in (SIM2REAL_LAUNCH, SWARM_LAUNCH, ESTIMATOR_LAUNCH, LOCALIZATION_LAUNCH):
        assert launches[path].find("arg[@name='pose_source']").get('default') == '0'
        assert launches[path].find("arg[@name='localization_source']").get('default') == ''
    sim2real = launches[SIM2REAL_LAUNCH]
    assert sim2real.find("arg[@name='use_mocap_target']").get('default') == 'auto'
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

    for args, source, alignment in (
        ((), '0', False),
        (('pose_source:=1',), '1', None),
        (('pose_source:=1', 'use_mocap_target:=true'), '1', True),
        (('use_mocap_target:=false',), '0', None),
        (('pose_source:=1', 'localization_source:=mocap'), 'mocap', False),
        (('localization_source:=lidar', 'use_mocap_target:=true'), 'lidar', True),
    ):
        nodes, params = load(SIM2REAL_LAUNCH, *args)
        assert params['/px4_estimator/pose_source'] == source
        assert params['/px4_estimator/estimator/mocap_to_world_xyz'] == estimator_config['mocap_to_world_xyz']
        assert ('mocap_target_bridge' in nodes) is (alignment is not None)
        if alignment is not None:
            assert params['/mocap_target_bridge/auto_align_on_startup'] is alignment

    nodes, params = load(SIM2REAL_LAUNCH, 'enable_residual:=true')
    assert params['/ctbr_residual_node/enable_residual_override'] is True
    nodes, params = load(SWARM_LAUNCH)
    assert 'px4_estimator' not in nodes
    assert params['/swarm_user_cmd/pose_source'] == '0'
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
