import py_compile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import yaml

from grab_sim2real.actuator_interface import ActuatorConfig
from grab_sim2real.ctbr_residual import RATE_LIMIT
from grab_sim2real.ros_bridge_core import (
    MocapTargetConfig,
    MocapTargetTracker,
    PlannerConfig,
    PlannerRuntime,
    ResidualBridgeConfig,
    ResidualBridgeRuntime,
)
from grab_sim2real.thrust_residual import THRUST_LIMIT

PKG_ROOT = Path(__file__).resolve().parents[1]


def test_5d_minco_planner_runtime_with_60deg_yaw_and_custom_actuator():
    p_cfg = PlannerConfig(
        vehicle_mass_kg=1.875,
        payload_mass_kg=0.30,
        grasp_speed_m_s=0.40,
    )
    a_cfg = ActuatorConfig(
        delta_max_m=0.1768,
        v_max_m_s=0.177,  # ~1.0s full-travel actuator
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
    )
    assert mission.end_time > mission.grasp_time > 0.0

    phases = set()
    for t in np.linspace(0.0, mission.end_time, 25):
        cmd, act = rt.sample_step(float(t))
        assert np.all(np.isfinite(cmd['position']))
        assert np.all(np.isfinite(cmd['velocity']))
        assert np.all(np.isfinite(cmd['acceleration']))
        assert np.isfinite(cmd['yaw']) and np.isfinite(cmd['yaw_dot'])
        assert 0.0 <= act.delta_target_m <= 0.1768 + 1e-6
        assert abs(act.delta_dot_m_s) <= 0.177 + 1e-6
        phases.add(cmd['phase'])
    assert 'pickup' in phases and 'transfer' in phases
    if mission.offset > 0.0:
        assert 'approach' in phases
    cmd0, _ = rt.sample_step(0.0)
    cmd_grasp, _ = rt.sample_step(mission.grasp_time)
    assert np.isclose(cmd0['yaw'], -np.deg2rad(60.0), atol=1e-4)
    assert np.isclose(cmd_grasp['yaw'], 0.0, atol=1e-4)


def test_ctbr_residual_bridge_safety_gating_and_bounds():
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

    # Disabled -> exact passthrough
    rt_off = ResidualBridgeRuntime(ResidualBridgeConfig(checkpoint_path=str(ckpt), enabled=False))
    th, rates, active = rt_off.step(
        baseline_throttle=0.47, baseline_rates=[0.1, -0.1, 0.05],
        armed=True, offboard=True, fsm_cmd=5, obs_age_s=0.01, **common,
    )
    assert not active and th == 0.47 and np.allclose(rates, [0.1, -0.1, 0.05])

    # Enabled, wrong FSM cmd or stale obs -> exact passthrough
    rt_on = ResidualBridgeRuntime(ResidualBridgeConfig(checkpoint_path=str(ckpt), enabled=True))
    th, rates, active = rt_on.step(
        baseline_throttle=0.47, baseline_rates=[0.1, -0.1, 0.05],
        armed=True, offboard=True, fsm_cmd=2, obs_age_s=0.01, **common,
    )
    assert not active and th == 0.47

    th, rates, active = rt_on.step(
        baseline_throttle=0.47, baseline_rates=[0.1, -0.1, 0.05],
        armed=True, offboard=True, fsm_cmd=5, obs_age_s=0.50, **common,
    )
    assert not active and th == 0.47

    # Active OFFBOARD cmd=5 with fresh obs -> bounded residual
    base_rates = np.array([0.1, -0.1, 0.05])
    th, rates, active = rt_on.step(
        baseline_throttle=0.47, baseline_rates=base_rates,
        armed=True, offboard=True, fsm_cmd=5, obs_age_s=0.01, **common,
    )
    assert active
    assert 0.05 <= th <= 0.90
    assert abs((th - 0.47) * rt_on.thr_to_acc) <= THRUST_LIMIT + 1e-6
    assert np.all(np.abs(rates - base_rates) <= RATE_LIMIT + 1e-6)


def test_ros1_configs_launch_and_node_syntax():
    cfg = yaml.safe_load((PKG_ROOT / 'config' / 'sim2real_grasp.yaml').read_text())
    assert cfg['vehicle_mass_kg'] == 1.875
    assert cfg['hover_thrust'] == 0.47
    assert cfg['enable_residual'] is False

    tree = ET.parse(PKG_ROOT / 'launch' / 'sim2real_grasp.launch')
    nodes = [elem.attrib.get('type') for elem in tree.getroot().findall('node')]
    assert 'mocap_target_bridge.py' in nodes
    assert 'grasp_planner_node.py' in nodes
    assert 'ctbr_residual_node.py' in nodes
    assert 'single_offboard_fsm' in nodes

    py_compile.compile(str(PKG_ROOT / 'scripts' / 'grasp_planner_node.py'), doraise=True)
    py_compile.compile(str(PKG_ROOT / 'scripts' / 'ctbr_residual_node.py'), doraise=True)
    py_compile.compile(str(PKG_ROOT / 'scripts' / 'mocap_target_bridge.py'), doraise=True)


def test_mocap_target_tracker_alignment_offset_and_jump_rejection():
    tracker = MocapTargetTracker(MocapTargetConfig(
        marker_to_box_offset_body_m=(0.0, 0.0, -0.04),
        ema_alpha=1.0,
        max_jump_m=0.25,
        timeout_s=0.20,
    ))
    # Align +90 deg rotation and +1.0 m X translation between mocap and odom
    tracker.align_from_vehicle_poses(
        vehicle_odom_pos=[1.0, 0.0, 1.0],
        vehicle_odom_yaw=np.pi / 2.0,
        vehicle_mocap_pos=[0.0, 0.0, 1.0],
        vehicle_mocap_yaw=0.0,
    )
    pos, yaw, ok = tracker.update([1.0, 0.0, 0.49], [0.0, 0.0, 0.0, 1.0], stamp_s=1.0)
    assert ok
    assert np.allclose(pos, [1.0, 1.0, 0.45], atol=1e-6)
    assert np.isclose(yaw, np.pi / 2.0, atol=1e-6)
    assert tracker.is_fresh(1.10) and not tracker.is_fresh(1.30)

    # Outlier spike > max_jump_m should be rejected
    pos2, yaw2, ok2 = tracker.update([3.0, 0.0, 0.49], [0.0, 0.0, 0.0, 1.0], stamp_s=1.15)
    assert not ok2
    assert np.allclose(pos2, pos) and np.isclose(yaw2, yaw)
