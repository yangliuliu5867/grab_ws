cmake_minimum_required(VERSION 3.10)
project(grab_minco_cpp LANGUAGES CXX)

find_package(Eigen3 3.3 REQUIRED NO_MODULE)
include(grab_minco_target.cmake)
set_target_properties(grab_minco_cpp PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/../src/grab_sim2real")
