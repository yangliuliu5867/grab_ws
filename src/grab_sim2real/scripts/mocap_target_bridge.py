#!/usr/bin/env python3
"""ROS 1 Noetic node: bridge motion-capture target rigid-body pose into /grab_sim2real/target_pose."""
import math
import numpy as np
import rospy
from geometry_msgs.msg import PoseStamped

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
            return rospy.get_param('~' + key, mcfg.get(key, default))

        cfg = MocapTargetConfig(
            mocap_to_odom_xyz=tuple(_p('mocap_to_odom_xyz', [0.0, 0.0, 0.0])),
            mocap_to_odom_yaw_rad=math.radians(float(_p('mocap_to_odom_yaw_deg', 0.0))),
            marker_to_box_offset_body_m=tuple(_p('marker_to_box_offset_body_m', [0.0, 0.0, 0.0])),
            ema_alpha=float(_p('ema_alpha', 0.35)),
            max_jump_m=float(_p('max_jump_m', 0.30)),
            timeout_s=float(_p('timeout_s', 0.25)),
        )
        self.tracker = MocapTargetTracker(cfg)
        self.auto_align = bool(_p('auto_align_on_startup', False))
        self.aligned = not self.auto_align
        self.vehicle_odom = None
        self.vehicle_mocap = None
        self.frame_id = str(_p('frame_id', 'world'))

        self.pub = rospy.Publisher(
            _p('output_target_topic', '/grab_sim2real/target_pose'),
            PoseStamped, queue_size=5,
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
        rospy.loginfo('mocap_target_bridge ready (auto_align=%s)', self.auto_align)

    def _veh_odom_cb(self, msg: PoseStamped):
        p = msg.pose.position
        self.vehicle_odom = (np.array([p.x, p.y, p.z], dtype=float), _quat_to_yaw(msg.pose.orientation))
        self._try_align()

    def _veh_mocap_cb(self, msg: PoseStamped):
        p = msg.pose.position
        self.vehicle_mocap = (np.array([p.x, p.y, p.z], dtype=float), _quat_to_yaw(msg.pose.orientation))
        self._try_align()

    def _try_align(self):
        if not self.aligned and self.vehicle_odom is not None and self.vehicle_mocap is not None:
            t_xyz, t_yaw = self.tracker.align_from_vehicle_poses(
                self.vehicle_odom[0], self.vehicle_odom[1],
                self.vehicle_mocap[0], self.vehicle_mocap[1],
            )
            self.aligned = True
            rospy.loginfo('Aligned mocap->odom: xyz=%s yaw=%.2f deg',
                          np.round(t_xyz, 4).tolist(), math.degrees(t_yaw))

    def _target_cb(self, msg: PoseStamped):
        if not self.aligned:
            return
        p = msg.pose.position
        q = msg.pose.orientation
        try:
            pos, yaw, accepted = self.tracker.update(
                [p.x, p.y, p.z], [q.x, q.y, q.z, q.w], rospy.Time.now().to_sec(),
            )
        except ValueError:
            return
        if not accepted:
            rospy.logwarn_throttle(1.0, 'Rejected mocap target jump > max_jump_m')
            return
        out = PoseStamped()
        out.header.stamp = rospy.Time.now()
        out.header.frame_id = self.frame_id
        out.pose.position.x, out.pose.position.y, out.pose.position.z = map(float, pos)
        qx, qy, qz, qw = _yaw_to_quat(yaw)
        out.pose.orientation.x, out.pose.orientation.y, out.pose.orientation.z, out.pose.orientation.w = qx, qy, qz, qw
        self.pub.publish(out)


if __name__ == '__main__':
    try:
        MocapTargetBridgeNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
