#ifndef FSM_CTRL_POSE_SOURCE_HPP
#define FSM_CTRL_POSE_SOURCE_HPP

#include <ros/ros.h>
#include <xmlrpcpp/XmlRpcValue.h>

#include <string>

enum class PoseSource { Mocap, Lidar };

inline bool ReadPoseSource(const ros::NodeHandle &private_node, PoseSource &source)
{
    XmlRpc::XmlRpcValue value;
    if (!private_node.getParam("pose_source", value) &&
        !private_node.getParam("localization_source", value))
    {
        source = PoseSource::Mocap;
        return true;
    }

    std::string mode;
    if (value.getType() == XmlRpc::XmlRpcValue::TypeInt)
    {
        mode = std::to_string(static_cast<int>(value));
    }
    else if (value.getType() == XmlRpc::XmlRpcValue::TypeString)
    {
        mode = static_cast<std::string>(value);
    }
    else
    {
        ROS_FATAL("pose_source must be an integer or string (0: MOCAP or 1: LIDAR)");
        return false;
    }

    if (mode == "0" || mode == "mocap")
    {
        source = PoseSource::Mocap;
        return true;
    }
    if (mode == "1" || mode == "lidar")
    {
        source = PoseSource::Lidar;
        return true;
    }

    ROS_FATAL("Invalid pose_source '%s' (expected 0: MOCAP or 1: LIDAR)", mode.c_str());
    return false;
}

#endif
