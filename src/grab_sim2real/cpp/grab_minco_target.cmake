# Shared target settings for standalone and catkin builds.
add_library(grab_minco_cpp SHARED "${CMAKE_CURRENT_LIST_DIR}/grab_minco_cpp.cpp")
target_link_libraries(grab_minco_cpp PRIVATE Eigen3::Eigen)
set_target_properties(grab_minco_cpp PROPERTIES
  CXX_STANDARD 14 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS NO)
target_compile_definitions(grab_minco_cpp PRIVATE EIGEN_DONT_PARALLELIZE)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(grab_minco_cpp PRIVATE -O3 -ffp-contract=off)
endif()
