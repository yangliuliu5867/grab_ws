#!/usr/bin/env python3
"""ROS 1 Noetic node: safety-gated 4-channel CTBR PPO residual over NMPC."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import rospy
import rospkg
from geometry_msgs.msg import PoseStamped, TwistStamped
from mavros_msgs.msg import AttitudeTarget, State
from quadrotor_msgs.msg import PositionCommand
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Int32

from grab_sim2real.ros_bridge_core import ResidualBridgeConfig, ResidualBridgeRuntime


class CtbrResidualNode:
    def __init__(self):
        rospy.init_node('ctbr_residual_node')
        pkg_path = Path(rospkg.RosPack().get_path('grab_sim2real'))
        default_ckpt = str(pkg_path / 'config' / 'fixed_full_ctbr_ppo_vehicle1875_500g_v1_step16384.pt')

        cfg = ResidualBridgeConfig(
            checkpoint_path=str(rospy.get_param('~checkpoint_path', default_ckpt)),
            control_dt_s=float(rospy.get_param('~control_dt_s', 0.02)),
            hover_thrust=float(rospy.get_param('~hover_thrust', 0.47)),
            gravity=float(rospy.get_param('~gravity', 9.8015)),
            min_throttle=float(rospy.get_param('~min_throttle', 0.05)),
            max_throttle=float(rospy.get_param('~max_throttle', 0.90)),
            rate_limit_rad_s=tuple(rospy.get_param('~rate_limit_rad_s', [-3.14, 3.14])),
            obs_timeout_s=float(rospy.get_param('~obs_timeout_s', 0.15)),
            enabled=bool(rospy.get_param('~enable_residual_override', rospy.get_param('~enable_residual', False))),
        )
        self.runtime = ResidualBridgeRuntime(cfg)

        self.pos = np.zeros(3, dtype=float)
        self.vel = np.zeros(3, dtype=float)
        self.quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)
        self.gyro = np.zeros(3, dtype=float)
        self.reference = (np.zeros(3), np.zeros(3), np.zeros(3), 0.0, 0.0)
        self.loaded = False
        self.armed = False
        self.offboard = False
        self.fsm_cmd = 0
        self.pose_stamp: rospy.Time | None = None
        self.vel_stamp: rospy.Time | None = None
        self.imu_stamp: rospy.Time | None = None
        self.ref_stamp: rospy.Time | None = None

        self.pub = rospy.Publisher(
            rospy.get_param('~output_attitude_topic', '/mavros/setpoint_raw/attitude'),
            AttitudeTarget, queue_size=10,
        )

        rospy.Subscriber(rospy.get_param('~pose_topic', '/mavros/local_position/pose'),
                         PoseStamped, self._pose_cb, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~vel_topic', '/mavros/local_position/velocity_local'),
                         TwistStamped, self._vel_cb, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~imu_topic', '/mavros/imu/data'),
                         Imu, self._imu_cb, queue_size=20, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~position_command_topic', '/position_command'),
                         PositionCommand, self._ref_cb, queue_size=10, tcp_nodelay=True)
        rospy.Subscriber(rospy.get_param('~loaded_topic', '/grab_sim2real/loaded'),
                         Bool, self._loaded_cb, queue_size=10)
        rospy.Subscriber('/mavros/state', State, self._state_cb, queue_size=10)
        rospy.Subscriber('/fsm_ctrl/command', Int32, self._fsm_cb, queue_size=10)
        rospy.Subscriber(rospy.get_param('~input_attitude_topic', '/fsm_ctrl/attitude_raw'),
                         AttitudeTarget, self._att_cb, queue_size=10, tcp_nodelay=True)

        rospy.loginfo('grab_sim2real ctbr_residual_node ready (enabled=%s, hover_thrust=%.3f)',
                      cfg.enabled, cfg.hover_thrust)

    def _pose_cb(self, msg: PoseStamped):
        p = msg.pose.position
        q = msg.pose.orientation
        self.pos = np.array([p.x, p.y, p.z], dtype=float)
        self.quat_xyzw = np.array([q.x, q.y, q.z, q.w], dtype=float)
        self.pose_stamp = rospy.Time.now()

    def _vel_cb(self, msg: TwistStamped):
        v = msg.twist.linear
        self.vel = np.array([v.x, v.y, v.z], dtype=float)
        now = rospy.Time.now()
        stamp_s = now.to_sec() if msg.header.stamp.is_zero() else msg.header.stamp.to_sec()
        self.runtime.update_velocity_estimate(self.vel, stamp_s)
        self.vel_stamp = now

    def _imu_cb(self, msg: Imu):
        w = msg.angular_velocity
        self.gyro = np.array([w.x, w.y, w.z], dtype=float)
        self.imu_stamp = rospy.Time.now()

    def _ref_cb(self, msg: PositionCommand):
        self.reference = (
            np.array([msg.position.x, msg.position.y, msg.position.z], dtype=float),
            np.array([msg.velocity.x, msg.velocity.y, msg.velocity.z], dtype=float),
            np.array([msg.acceleration.x, msg.acceleration.y, msg.acceleration.z], dtype=float),
            float(msg.yaw),
            float(msg.yaw_dot),
        )
        self.ref_stamp = rospy.Time.now()

    def _loaded_cb(self, msg: Bool):
        self.loaded = bool(msg.data)

    def _state_cb(self, msg: State):
        self.armed = bool(msg.armed)
        self.offboard = (msg.mode == 'OFFBOARD')

    def _fsm_cb(self, msg: Int32):
        self.fsm_cmd = int(msg.data)

    def _worst_obs_age_s(self) -> float:
        stamps = (self.pose_stamp, self.vel_stamp, self.imu_stamp, self.ref_stamp)
        if any(s is None for s in stamps):
            return 1e9
        now = rospy.Time.now()
        return max((now - s).to_sec() for s in stamps)

    def _att_cb(self, msg: AttitudeTarget):
        age = self._worst_obs_age_s()
        base_rates = [msg.body_rate.x, msg.body_rate.y, msg.body_rate.z]
        throttle, rates, _ = self.runtime.step(
            baseline_throttle=msg.thrust,
            baseline_rates=base_rates,
            pos=self.pos,
            vel=self.vel,
            quat_xyzw=self.quat_xyzw,
            gyro=self.gyro,
            reference=self.reference,
            loaded=self.loaded,
            armed=self.armed,
            offboard=self.offboard,
            fsm_cmd=self.fsm_cmd,
            obs_age_s=age,
        )
        out = AttitudeTarget()
        out.header = msg.header
        out.type_mask = msg.type_mask
        out.orientation = msg.orientation
        out.body_rate.x, out.body_rate.y, out.body_rate.z = map(float, rates)
        out.thrust = float(throttle)
        self.pub.publish(out)


if __name__ == '__main__':
    try:
        CtbrResidualNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
