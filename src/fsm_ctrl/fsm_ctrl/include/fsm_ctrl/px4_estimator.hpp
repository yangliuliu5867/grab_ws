#ifndef _PX4_ESTIMATOR_HPP_
#define _PX4_ESTIMATOR_HPP_

#include <cmath>
#include <string>
#include <vector>

#include <eigen3/Eigen/Dense>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <ros/ros.h>
#include <std_msgs/Bool.h>

#include <ctrl_math/ctrl_math.hpp>

static Eigen::Vector3d pos_fcu = Eigen::Vector3d::Zero();
static Eigen::Quaterniond quat_fcu = Eigen::Quaterniond::Identity();
static Eigen::Vector3d euler_fcu = Eigen::Vector3d::Zero();
static ros::Time fcu_pose_stamp;
static bool has_fcu_pose = false;

static std::string localization_source = "lidar";
static double lidar_to_body_pitch_deg = 0.0;
static Eigen::Vector3d mocap_marker_to_body_xyz = Eigen::Vector3d::Zero();
static Eigen::Quaterniond mocap_marker_to_body_quat = Eigen::Quaterniond::Identity();
static Eigen::Vector3d mocap_to_world_xyz = Eigen::Vector3d::Zero();
static double mocap_to_world_yaw_rad = 0.0;
static double pose_timeout_s = 0.25;

static bool has_prev_ext_pose = false;
static Eigen::Vector3d prev_ext_pos = Eigen::Vector3d::Zero();
static ros::Time prev_ext_stamp;
static Eigen::Vector3d filtered_ext_vel = Eigen::Vector3d::Zero();

static std_msgs::Bool ekf_ready;
static geometry_msgs::PoseStamped vision_pose;
static ros::Time vision_rx_stamp;
static bool has_vision_pose = false;
static ros::Publisher vision_pub;
static ros::Publisher selected_odom_pub;

void LidarCallback(const nav_msgs::Odometry::ConstPtr &msg);
void MocapCallback(const geometry_msgs::PoseStamped::ConstPtr &msg);
void FcuPoseCallback(const geometry_msgs::PoseStamped::ConstPtr &msg);

#endif
