#!/usr/bin/env python3
"""ROS 1 Noetic node: bridge motion-capture target rigid-body pose & twist into world frame."""
from __future__ import annotations

import math
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped, TwistStamped

from grab_sim2real.ros_bridge_core import MocapTargetConfig, MocapTargetTracker


def _quat_to_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _yaw_to_quat(yaw: float):
    half = 0.5 * float(yaw)
    return 0.0, 0.0, math.sin(half), math.cos(half)


class MocapTargetBridgeNode:
    def __init__(self):
        rospy.init_node('mocap_target_bridge')
        mcfg = rospy.get_param('~mocap', {})

        def _p(key, default):
            val = rospy.get_param('~' + key, None)
            if val is not None and val != '':
                return val
            return mcfg.get(key, default)

        cfg = MocapTargetConfig(
            mocap_to_odom_xyz=tuple(_p('mocap_to_odom_xyz', [0.0, 0.0, 0.0])),
            mocap_to_odom_yaw_rad=math.radians(float(_p('mocap_to_odom_yaw_deg', 0.0))),
            marker_to_box_offset_body_m=tuple(_p('marker_to_box_offset_body_m', [0.0, 0.0, 0.0])),
            ema_alpha=float(_p('ema_alpha', 0.35)),
            vel_ema_alpha=float(_p('vel_ema_alpha', 0.25)),
            max_jump_m=float(_p('max_jump_m', 0.30)),
            reacquire_after_rejects=int(_p('reacquire_after_rejects', 5)),
            timeout_s=float(_p('timeout_s', 0.25)),
            reject_repeated_pose=rospy.get_param('~grasp_confirm_mode', 'current') == 'mocap_carry',
        )
        self.tracker = MocapTargetTracker(cfg)
        # In dual-mocap mode (drone + target in same VRPN world), keep auto_align_on_startup=False!
        self.auto_align = bool(_p('auto_align_on_startup', False))
        self.align_samples = max(1, int(_p('align_samples', 20)))
        self.max_pair_dt_s = float(_p('max_pair_dt_s', 0.05))
        self.aligned = not self.auto_align
        self.vehicle_odom = None
        self.vehicle_mocap = None
        self._odom_pos_batch = []
        self._odom_yaw_batch = []
        self._mocap_pos_batch = []
        self._mocap_yaw_batch = []
        self.frame_id = str(_p('frame_id', 'world'))

        self.pub = rospy.Publisher(
            _p('output_target_topic', '/grab_sim2real/target_pose'),
            PoseStamped, queue_size=5,
        )
        self.twist_pub = rospy.Publisher(
            _p('output_target_twist_topic', '/grab_sim2real/target_twist'),
            TwistStamped, queue_size=5,
        )
        rospy.Subscriber(
            _p('mocap_target_topic', '/vrpn_client_node/target_box/pose'),
            PoseStamped, self._target_cb, queue_size=10, tcp_nodelay=True,
        )
        if self.auto_align:
            rospy.Subscriber(
                _p('vehicle_odom_pose_topic', '/mavros/local_position/pose'),
                PoseStamped, self._veh_odom_cb, queue_size=10, tcp_nodelay=True,
            )
            rospy.Subscriber(
                _p('mocap_vehicle_topic', '/vrpn_client_node/drone/pose'),
                PoseStamped, self._veh_mocap_cb, queue_size=10, tcp_nodelay=True,
            )
        rospy.loginfo('mocap_target_bridge ready (auto_align=%s, samples=%d)',
                      self.auto_align, self.align_samples)

    def _veh_odom_cb(self, msg: PoseStamped):
        p = msg.pose.position
        stamp = rospy.Time.now().to_sec() if msg.header.stamp.is_zero() else msg.header.stamp.to_sec()
        self.vehicle_odom = (np.array([p.x, p.y, p.z], dtype=float), _quat_to_yaw(msg.pose.orientation), stamp)
        self._try_align()

    def _veh_mocap_cb(self, msg: PoseStamped):
        p = msg.pose.position
        stamp = rospy.Time.now().to_sec() if msg.header.stamp.is_zero() else msg.header.stamp.to_sec()
        self.vehicle_mocap = (np.array([p.x, p.y, p.z], dtype=float), _quat_to_yaw(msg.pose.orientation), stamp)
        self._try_align()

    def _try_align(self):
        if self.aligned or self.vehicle_odom is None or self.vehicle_mocap is None:
            return
        if abs(self.vehicle_odom[2] - self.vehicle_mocap[2]) > self.max_pair_dt_s:
            return
        self._odom_pos_batch.append(self.vehicle_odom[0])
        self._odom_yaw_batch.append(self.vehicle_odom[1])
        self._mocap_pos_batch.append(self.vehicle_mocap[0])
        self._mocap_yaw_batch.append(self.vehicle_mocap[1])
        self.vehicle_odom = None
        self.vehicle_mocap = None
        if len(self._odom_pos_batch) >= self.align_samples:
            t_xyz, t_yaw = self.tracker.align_from_pose_batches(
                self._odom_pos_batch, self._odom_yaw_batch,
                self._mocap_pos_batch, self._mocap_yaw_batch,
            )
            self.aligned = True
            rospy.loginfo('Aligned mocap->odom over %d pairs: xyz=%s yaw=%.2f deg',
                          len(self._odom_pos_batch), np.round(t_xyz, 4).tolist(), math.degrees(t_yaw))

    def _target_cb(self, msg: PoseStamped):
        if not self.aligned:
            return
        p = msg.pose.position
        q = msg.pose.orientation
        now = rospy.Time.now()
        stamp = msg.header.stamp
        if stamp.is_zero() or abs((now - stamp).to_sec()) > self.tracker.cfg.timeout_s:
            return
        try:
            pos, yaw, accepted = self.tracker.update(
                [p.x, p.y, p.z], [q.x, q.y, q.z, q.w], stamp.to_sec(),
            )
        except ValueError:
            return
        if not accepted:
            rospy.logwarn_throttle(1.0, 'Rejected mocap target jump, duplicate pose, or non-increasing stamp')
            return

        out = PoseStamped()
        out.header.stamp = stamp
        out.header.frame_id = self.frame_id
        out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, pos)
        qx, qy, qz, qw = _yaw_to_quat(yaw)
        out.pose.orientation.x, out.pose.orientation.y, out.pose.orientation.z, out.pose.orientation.w = qx, qy, qz, qw
        self.pub.publish(out)

        tw = TwistStamped()
        tw.header = out.header
        tw.twist.linear.x, tw.twist.linear.y, tw.twist.linear.z = map(float, self.tracker.filtered_vel)
        self.twist_pub.publish(tw)


if __name__ == '__main__':
    try:
        MocapTargetBridgeNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
