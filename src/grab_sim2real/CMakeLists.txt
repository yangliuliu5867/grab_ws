cmake_minimum_required(VERSION 3.0.2)
project(grab_sim2real)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  std_srvs
  geometry_msgs
  nav_msgs
  sensor_msgs
  mavros_msgs
  quadrotor_msgs
)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
include(cpp/grab_minco_target.cmake)

catkin_python_setup()

catkin_package()

install(TARGETS grab_minco_cpp
  LIBRARY DESTINATION ${CATKIN_PACKAGE_LIB_DESTINATION}
)

catkin_install_python(PROGRAMS
  scripts/grasp_planner_node.py
  scripts/ctbr_residual_node.py
  scripts/mocap_target_bridge.py
  scripts/m2006_actuator_node.py
  scripts/calibrate_m2006_grasp.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY config launch
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
