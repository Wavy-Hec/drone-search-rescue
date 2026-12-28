cmake_minimum_required(VERSION 3.16)
project(explorer LANGUAGES CXX)

# `colcon build` with ROS 2 sourced makes everything. Plain CMake makes the explorer, its tests and explore_floor, and
# needs only Eigen and GoogleTest.
find_package(ament_cmake QUIET)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
add_compile_options(-Wall -Wextra -Wpedantic -Wshadow -Wconversion)

if(ament_cmake_FOUND)
  find_package(lidar_slam REQUIRED)
else()
  set(BUILD_TESTING OFF)  # not the tests of the SLAM
  add_subdirectory(../lidar_slam ${CMAKE_BINARY_DIR}/lidar_slam)
  unset(BUILD_TESTING)  # from here on as the user wants it
endif()

# the explorer itself: no ROS in it
add_library(${PROJECT_NAME}_core STATIC src/body.cpp src/camera.cpp src/explorer.cpp src/follower.cpp src/frontiers.cpp
  src/grid_map.cpp src/navigator.cpp src/people.cpp src/pilot.cpp src/search.cpp src/way_out.cpp src/ways.cpp)
target_include_directories(${PROJECT_NAME}_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(${PROJECT_NAME}_core PUBLIC lidar_slam::lidar_slam_core)

# a robot in a simple 2-D simulator, and the whole thing without ROS
add_library(${PROJECT_NAME}_simulation STATIC src/exploration.cpp src/simulated_camera.cpp src/simulated_robot.cpp)
target_include_directories(${PROJECT_NAME}_simulation PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_link_libraries(${PROJECT_NAME}_simulation PUBLIC ${PROJECT_NAME}_core)
set_target_properties(${PROJECT_NAME}_core ${PROJECT_NAME}_simulation PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_executable(explore_floor src/explore_floor.cpp src/film.cpp)
target_link_libraries(explore_floor ${PROJECT_NAME}_simulation)

# the same for a robot in another simulator: scans in, commands out
add_executable(pilot src/pilot_main.cpp src/film.cpp)
target_link_libraries(pilot ${PROJECT_NAME}_core)
add_executable(simulated_camera src/simulated_camera_main.cpp)
target_link_libraries(simulated_camera ${PROJECT_NAME}_simulation)

# the ROS 2 nodes
if(ament_cmake_FOUND)
  set(ros_packages geometry_msgs nav_msgs rcl_interfaces rclcpp rclcpp_components rosgraph_msgs sensor_msgs std_msgs
                   tf2 tf2_geometry_msgs tf2_ros vision_msgs visualization_msgs)
  foreach(package IN LISTS ros_packages)
    find_package(${package} REQUIRED)
  endforeach()
  add_library(${PROJECT_NAME}_components SHARED src/album.cpp src/detections.cpp src/explorer_node.cpp
    src/simulated_robot_node.cpp)
  target_link_libraries(${PROJECT_NAME}_components ${PROJECT_NAME}_simulation)
  ament_target_dependencies(${PROJECT_NAME}_components SYSTEM ${ros_packages})
  rclcpp_components_register_node(${PROJECT_NAME}_components PLUGIN "explorer::ExplorerNode" EXECUTABLE
                                  explorer_node)
  rclcpp_components_register_node(${PROJECT_NAME}_components PLUGIN "explorer::SimulatedRobotNode" EXECUTABLE
                                  simulated_robot)
  install(TARGETS ${PROJECT_NAME}_components LIBRARY DESTINATION lib)
  install(TARGETS explore_floor pilot simulated_camera DESTINATION lib/${PROJECT_NAME})
  install(DIRECTORY floors launch rviz DESTINATION share/${PROJECT_NAME})
endif()

include(CTest)
if(BUILD_TESTING)
  set(core_tests test_camera test_exploration test_explorer test_follower test_frontiers test_grid_map test_navigator
    test_people test_pilot test_search test_simulated_camera test_simulated_robot test_way_out test_ways)
  if(ament_cmake_FOUND)
    find_package(ament_cmake_gtest REQUIRED)
    find_package(ament_cmake_ros REQUIRED)
    find_package(class_loader REQUIRED)
    foreach(name IN LISTS core_tests)
      ament_add_gtest(${name} test/${name}.cpp)
      target_link_libraries(${name} ${PROJECT_NAME}_simulation)
    endforeach()
    foreach(name test_album test_detections)
      ament_add_gtest(${name} test/${name}.cpp)
      target_link_libraries(${name} ${PROJECT_NAME}_components)
      ament_target_dependencies(${name} SYSTEM ${ros_packages})
    endforeach()
    # on a ROS domain of its own, so that no other robot or test can talk into it
    ament_add_ros_isolated_gtest(test_nodes test/test_nodes.cpp TIMEOUT 120)
    target_link_libraries(test_nodes ${PROJECT_NAME}_components)
    ament_target_dependencies(test_nodes SYSTEM class_loader ${ros_packages})
  else()
    find_package(GTest REQUIRED)
    include(GoogleTest)
    foreach(name IN LISTS core_tests)
      add_executable(${name} test/${name}.cpp)
      target_link_libraries(${name} ${PROJECT_NAME}_simulation GTest::gtest_main)
      gtest_discover_tests(${name})
    endforeach()
  endif()
endif()

if(ament_cmake_FOUND)
  ament_package()
endif()
