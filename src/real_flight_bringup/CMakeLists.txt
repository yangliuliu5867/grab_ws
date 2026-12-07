cmake_minimum_required(VERSION 3.0.2)
project(real_flight_bringup)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  rospy
  std_msgs
  sensor_msgs
  geometry_msgs
  nav_msgs
  mavros_msgs
  quadrotor_msgs
)
find_package(Eigen3 REQUIRED)

catkin_package()

include_directories(${catkin_INCLUDE_DIRS} ${EIGEN3_INCLUDE_DIRS})

add_executable(lidar_imu_state_bridge src/lidar_imu_state_bridge.cpp)
add_dependencies(lidar_imu_state_bridge ${catkin_EXPORTED_TARGETS})
target_link_libraries(lidar_imu_state_bridge ${catkin_LIBRARIES})

catkin_install_python(PROGRAMS
  scripts/thrust_calibrate_nmpc.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)

install(TARGETS lidar_imu_state_bridge
  RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)
