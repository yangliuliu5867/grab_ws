/**
 * @file px4_estimator.cpp
 * @brief Forward external localization (Mocap VRPN or Point-LIO) to PX4 vision input and the flight stack.
 */

#include <fsm_ctrl/px4_estimator.hpp>
#include <fsm_ctrl/pose_source.hpp>

namespace
{
double WrapAngle(double angle)
{
    return std::atan2(std::sin(angle), std::cos(angle));
}

bool ValidPose(const geometry_msgs::Point &p, const geometry_msgs::Quaternion &q)
{
    if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
        !std::isfinite(q.w) || !std::isfinite(q.x) || !std::isfinite(q.y) || !std::isfinite(q.z))
    {
        return false;
    }
    const double norm = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return std::isfinite(norm) && norm > 1e-6;
}
}  // namespace

void LidarCallback(const nav_msgs::Odometry::ConstPtr &msg)
{
    if (!ValidPose(msg->pose.pose.position, msg->pose.pose.orientation))
    {
        ROS_WARN_THROTTLE(1.0, "px4_estimator: rejected invalid Point-LIO pose");
        return;
    }

    const Eigen::Quaterniond lidar_orientation(
        msg->pose.pose.orientation.w,
        msg->pose.pose.orientation.x,
        msg->pose.pose.orientation.y,
        msg->pose.pose.orientation.z);
    const Eigen::Quaterniond lidar_to_body(
        Eigen::AngleAxisd(
            lidar_to_body_pitch_deg * M_PI / 180.0,
            Eigen::Vector3d::UnitY()));
    const Eigen::Quaterniond body_orientation =
        (lidar_orientation.normalized() * lidar_to_body).normalized();

    vision_pose.header.stamp = msg->header.stamp.isZero() ? ros::Time::now() : msg->header.stamp;
    vision_pose.header.frame_id = "map";
    vision_pose.pose.position = msg->pose.pose.position;
    vision_pose.pose.orientation.w = body_orientation.w();
    vision_pose.pose.orientation.x = body_orientation.x();
    vision_pose.pose.orientation.y = body_orientation.y();
    vision_pose.pose.orientation.z = body_orientation.z();
    vision_pub.publish(vision_pose);
    vision_rx_stamp = ros::Time::now();
    has_vision_pose = true;

    nav_msgs::Odometry selected_odom = *msg;
    selected_odom.header.stamp = vision_pose.header.stamp;
    selected_odom.header.frame_id = "world";
    selected_odom.child_frame_id = "base_link";
    selected_odom.pose.pose.orientation = vision_pose.pose.orientation;
    selected_odom_pub.publish(selected_odom);
}

void MocapCallback(const geometry_msgs::PoseStamped::ConstPtr &msg)
{
    if (!ValidPose(msg->pose.position, msg->pose.orientation))
    {
        ROS_WARN_THROTTLE(1.0, "px4_estimator: rejected invalid mocap pose");
        return;
    }

    const Eigen::Vector3d p_marker(
        msg->pose.position.x,
        msg->pose.position.y,
        msg->pose.position.z);
    const Eigen::Quaterniond q_marker = Eigen::Quaterniond(
        msg->pose.orientation.w,
        msg->pose.orientation.x,
        msg->pose.orientation.y,
        msg->pose.orientation.z).normalized();

    // Rigid-body extrinsic from mocap marker centroid/axes to FCU control origin/axes:
    // T_M_B = T_M_D * T_D_B, followed by optional fixed world alignment T_W_M.
    const Eigen::Vector3d p_mocap_body = p_marker + q_marker * mocap_marker_to_body_xyz;
    const Eigen::Quaterniond q_mocap_body = (q_marker * mocap_marker_to_body_quat).normalized();

    const Eigen::Quaterniond q_world_align(
        Eigen::AngleAxisd(mocap_to_world_yaw_rad, Eigen::Vector3d::UnitZ()));
    const Eigen::Vector3d p_world = q_world_align * p_mocap_body + mocap_to_world_xyz;
    const Eigen::Quaterniond q_world = (q_world_align * q_mocap_body).normalized();

    const ros::Time stamp = msg->header.stamp.isZero() ? ros::Time::now() : msg->header.stamp;
    if (has_prev_ext_pose)
    {
        const double dt = (stamp - prev_ext_stamp).toSec();
        if (dt > 1e-4 && dt < 0.25)
        {
            const Eigen::Vector3d raw_vel = (p_world - prev_ext_pos) / dt;
            filtered_ext_vel = 0.65 * filtered_ext_vel + 0.35 * raw_vel;
        }
        else if (dt < 0.0)
        {
            ROS_WARN_THROTTLE(1.0, "px4_estimator: non-monotonic mocap timestamp (dt=%.4f s)", dt);
            has_prev_ext_pose = false;
            return;
        }
    }
    prev_ext_pos = p_world;
    prev_ext_stamp = stamp;
    has_prev_ext_pose = true;

    vision_pose.header.stamp = stamp;
    vision_pose.header.frame_id = "map";
    vision_pose.pose.position.x = p_world.x();
    vision_pose.pose.position.y = p_world.y();
    vision_pose.pose.position.z = p_world.z();
    vision_pose.pose.orientation.w = q_world.w();
    vision_pose.pose.orientation.x = q_world.x();
    vision_pose.pose.orientation.y = q_world.y();
    vision_pose.pose.orientation.z = q_world.z();
    vision_pub.publish(vision_pose);
    vision_rx_stamp = ros::Time::now();
    has_vision_pose = true;

    nav_msgs::Odometry selected_odom;
    selected_odom.header.stamp = stamp;
    selected_odom.header.frame_id = "world";
    selected_odom.child_frame_id = "base_link";
    selected_odom.pose.pose = vision_pose.pose;
    selected_odom.twist.twist.linear.x = filtered_ext_vel.x();
    selected_odom.twist.twist.linear.y = filtered_ext_vel.y();
    selected_odom.twist.twist.linear.z = filtered_ext_vel.z();
    selected_odom_pub.publish(selected_odom);
}

void FcuPoseCallback(const geometry_msgs::PoseStamped::ConstPtr &msg)
{
    if (!ValidPose(msg->pose.position, msg->pose.orientation))
    {
        return;
    }
    pos_fcu = Eigen::Vector3d(
        msg->pose.position.x,
        msg->pose.position.y,
        msg->pose.position.z);
    quat_fcu = Eigen::Quaterniond(
        msg->pose.orientation.w,
        msg->pose.orientation.x,
        msg->pose.orientation.y,
        msg->pose.orientation.z).normalized();
    euler_fcu = QuatToEuler(quat_fcu);
    fcu_pose_stamp = ros::Time::now();
    has_fcu_pose = true;
}

int main(int argc, char **argv)
{
    ros::init(argc, argv, "px4_estimator");
    ros::NodeHandle nh;
    ros::NodeHandle pnh("~");

    PoseSource pose_source;
    if (!ReadPoseSource(pnh, pose_source))
    {
        return 1;
    }
    pnh.param("lidar_to_body_pitch_deg", lidar_to_body_pitch_deg, -25.3);
    pnh.param("pose_timeout_s", pose_timeout_s, 0.25);

    std::vector<double> marker_xyz{0.0, 0.0, 0.0};
    std::vector<double> marker_rpy_deg{0.0, 0.0, 0.0};
    std::vector<double> world_xyz{0.0, 0.0, 0.0};
    double world_yaw_deg = 0.0;
    if (!pnh.getParam("estimator/mocap_marker_to_body_xyz", marker_xyz))
    {
        pnh.getParam("mocap_marker_to_body_xyz", marker_xyz);
    }
    if (!pnh.getParam("estimator/mocap_marker_to_body_rpy_deg", marker_rpy_deg))
    {
        pnh.getParam("mocap_marker_to_body_rpy_deg", marker_rpy_deg);
    }
    if (!pnh.getParam("estimator/mocap_to_world_xyz", world_xyz))
    {
        pnh.getParam("mocap_to_world_xyz", world_xyz);
    }
    if (!pnh.getParam("estimator/mocap_to_world_yaw_deg", world_yaw_deg))
    {
        pnh.param("mocap_to_world_yaw_deg", world_yaw_deg, 0.0);
    }
    if (marker_xyz.size() == 3)
    {
        mocap_marker_to_body_xyz = Eigen::Vector3d(marker_xyz[0], marker_xyz[1], marker_xyz[2]);
    }
    if (marker_rpy_deg.size() == 3)
    {
        mocap_marker_to_body_quat = EulerToQuat(
            marker_rpy_deg[0] * M_PI / 180.0,
            marker_rpy_deg[1] * M_PI / 180.0,
            marker_rpy_deg[2] * M_PI / 180.0).normalized();
    }
    if (world_xyz.size() == 3)
    {
        mocap_to_world_xyz = Eigen::Vector3d(world_xyz[0], world_xyz[1], world_xyz[2]);
    }
    mocap_to_world_yaw_rad = world_yaw_deg * M_PI / 180.0;

    ros::Publisher ready_pub =
        nh.advertise<std_msgs::Bool>("/fsm_ctrl/ekf_ready", 1);
    vision_pub =
        nh.advertise<geometry_msgs::PoseStamped>("/mavros/vision_pose/pose", 1);
    selected_odom_pub =
        pnh.advertise<nav_msgs::Odometry>("odom_out", 10);

    ros::Subscriber ext_sub;
    if (pose_source == PoseSource::Mocap)
    {
        ext_sub = pnh.subscribe<geometry_msgs::PoseStamped>(
            "mocap_pose", 10, MocapCallback, ros::TransportHints().tcpNoDelay());
        ROS_INFO("px4_estimator pose_source=0: MOCAP, topic=%s", ext_sub.getTopic().c_str());
    }
    else
    {
        ext_sub = pnh.subscribe<nav_msgs::Odometry>(
            "lidar_odom", 1, LidarCallback, ros::TransportHints().tcpNoDelay());
        ROS_INFO("px4_estimator pose_source=1: LIDAR, topic=%s (pitch=%.2f deg)",
                 ext_sub.getTopic().c_str(), lidar_to_body_pitch_deg);
    }

    const ros::Subscriber pose_sub =
        nh.subscribe<geometry_msgs::PoseStamped>(
            "/mavros/local_position/pose", 10, FcuPoseCallback,
            ros::TransportHints().tcpNoDelay());

    ros::Rate rate(100.0);
    while (ros::ok())
    {
        ros::spinOnce();
        const ros::Time now = ros::Time::now();
        const bool vision_fresh = has_vision_pose && (now - vision_rx_stamp).toSec() <= pose_timeout_s;
        const bool fcu_fresh = has_fcu_pose && (now - fcu_pose_stamp).toSec() <= pose_timeout_s;

        const Eigen::Vector3d vision_position(
            vision_pose.pose.position.x,
            vision_pose.pose.position.y,
            vision_pose.pose.position.z);
        const Eigen::Vector3d vision_euler = QuatToEuler(
            vision_pose.pose.orientation.w,
            vision_pose.pose.orientation.x,
            vision_pose.pose.orientation.y,
            vision_pose.pose.orientation.z);
        const double yaw_err = WrapAngle(vision_euler.z() - euler_fcu.z());
        ekf_ready.data =
            vision_fresh &&
            fcu_fresh &&
            std::abs(vision_position.x() - pos_fcu.x()) < 0.05 &&
            std::abs(vision_position.y() - pos_fcu.y()) < 0.05 &&
            std::abs(vision_position.z() - pos_fcu.z()) < 0.05 &&
            std::abs(yaw_err) < M_PI / 20.0;
        ready_pub.publish(ekf_ready);

        rate.sleep();
    }

    return 0;
}
