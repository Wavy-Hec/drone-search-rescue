cmake_minimum_required(VERSION 3.16)
project(lidar_slam LANGUAGES CXX)

# `colcon build` with ROS 2 sourced makes everything. Plain CMake makes the SLAM, its tests and run_log, and needs only
# Eigen and GoogleTest.
find_package(ament_cmake QUIET)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion)
option(LIDAR_SLAM_SANITIZE "Find memory errors and undefined behaviour while the tests run" OFF)
if(LIDAR_SLAM_SANITIZE)
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
  add_link_options(-fsanitize=address,undefined)
endif()

# The SLAM itself: no ROS in it. STATIC, because ament makes shared libraries the default as soon as CMake runs a second
# time, and then the installed node would miss this one.
find_package(Eigen3 REQUIRED NO_MODULE)
add_library(${PROJECT_NAME}_core STATIC src/deskew.cpp src/keyframe.cpp src/loop_closer.cpp src/nearby_walls.cpp
  src/occupancy_grid.cpp src/pose_graph.cpp src/scan_matcher.cpp src/slam.cpp src/turning_laser_slam.cpp
  src/wide_search.cpp)
target_include_directories(${PROJECT_NAME}_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include/${PROJECT_NAME}>)
target_link_libraries(${PROJECT_NAME}_core PUBLIC Eigen3::Eigen)
add_library(${PROJECT_NAME}::${PROJECT_NAME}_core ALIAS ${PROJECT_NAME}_core)  # the name it has for other packages
set_target_properties(${PROJECT_NAME}_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# the SLAM on a recorded log
add_executable(run_log src/run_log.cpp)
target_link_libraries(run_log ${PROJECT_NAME}_core)

# the ROS 2 node
if(ament_cmake_FOUND)
  set(ros_packages geometry_msgs message_filters nav_msgs rcl_interfaces rclcpp rclcpp_components rosgraph_msgs sensor_msgs tf2
                   tf2_geometry_msgs tf2_ros)
  foreach(package IN LISTS ros_packages)
    find_package(${package} REQUIRED)
  endforeach()
  add_library(${PROJECT_NAME}_component SHARED src/lidar_slam_node.cpp)
  target_link_libraries(${PROJECT_NAME}_component ${PROJECT_NAME}_core)
  ament_target_dependencies(${PROJECT_NAME}_component SYSTEM ${ros_packages})
  # makes the executable, and lets the node be loaded into a container next to others
  rclcpp_components_register_node(${PROJECT_NAME}_component PLUGIN "lidar_slam::LidarSlamNode" EXECUTABLE
                                  ${PROJECT_NAME}_node)
  add_executable(play_log src/play_log.cpp)
  target_link_libraries(play_log ${PROJECT_NAME}_core)
  ament_target_dependencies(play_log SYSTEM ${ros_packages})
  install(TARGETS ${PROJECT_NAME}_component LIBRARY DESTINATION lib)
  install(TARGETS run_log play_log DESTINATION lib/${PROJECT_NAME})
  install(DIRECTORY launch rviz DESTINATION share/${PROJECT_NAME})
  # the SLAM as a library, for the package `explorer`
  install(TARGETS ${PROJECT_NAME}_core EXPORT ${PROJECT_NAME}_core ARCHIVE DESTINATION lib)
  install(DIRECTORY include/ DESTINATION include/${PROJECT_NAME})
  ament_export_targets(${PROJECT_NAME}_core HAS_LIBRARY_TARGET)
  ament_export_dependencies(Eigen3)
endif()

include(CTest)
if(BUILD_TESTING)
  set(core_tests test_deskew test_geometry test_keyframe test_laser_log test_loop_closer test_nearby_walls
    test_occupancy_grid test_pose_graph test_run_log test_scan_matcher test_slam test_turning_laser_slam test_wide_search)
  if(ament_cmake_FOUND)
    find_package(ament_cmake_gtest REQUIRED)
    find_package(ament_cmake_ros REQUIRED)
    foreach(name IN LISTS core_tests)
      ament_add_gtest(${name} test/${name}.cpp)
      target_include_directories(${name} PRIVATE src)
      target_link_libraries(${name} ${PROJECT_NAME}_core)
    endforeach()
    # on a ROS domain of its own, so that no other robot or test can talk into it
    ament_add_ros_isolated_gtest(test_node test/test_node.cpp TIMEOUT 60)
    target_link_libraries(test_node ${PROJECT_NAME}_component)
    ament_target_dependencies(test_node SYSTEM ${ros_packages})
  else()
    find_package(GTest REQUIRED)
    include(GoogleTest)
    foreach(name IN LISTS core_tests)
      add_executable(${name} test/${name}.cpp)
      target_include_directories(${name} PRIVATE src)
      target_link_libraries(${name} ${PROJECT_NAME}_core GTest::gtest_main)
      gtest_discover_tests(${name})
    endforeach()
  endif()
  add_dependencies(test_run_log run_log)
  target_compile_definitions(test_run_log PRIVATE RUN_LOG="$<TARGET_FILE:run_log>")
endif()

if(ament_cmake_FOUND)
  ament_package()
endif()
