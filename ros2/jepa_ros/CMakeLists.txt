cmake_minimum_required(VERSION 3.16)
project(jepa_ros)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(jepa_msgs REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)

option(JEPA_ROS_USE_INSTALLED "Link an installed jepa (find_package) instead of the enclosing repository" OFF)
if(JEPA_ROS_USE_INSTALLED)
  find_package(jepa 0.6 REQUIRED)
else()
  # REALPATH: the package may be symlinked into a workspace. Static and position independent, so that
  # the component library is the only file to install.
  get_filename_component(_jepa_root ${CMAKE_CURRENT_SOURCE_DIR}/../.. REALPATH)
  if(NOT EXISTS ${_jepa_root}/include/jepa.h)
    message(FATAL_ERROR "${_jepa_root} is not jepa.cpp; use -DJEPA_ROS_USE_INSTALLED=ON with an installed one")
  endif()
  set(BUILD_SHARED_LIBS OFF)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  add_subdirectory(${_jepa_root} jepa.cpp)
endif()

add_library(jepa_ros_nodes SHARED src/embed_node.cpp src/planner_node.cpp)
target_compile_options(jepa_ros_nodes PRIVATE -Wall -Wextra)
target_link_libraries(jepa_ros_nodes PRIVATE jepa::jepa rclcpp::rclcpp rclcpp_components::component
                      ${jepa_msgs_TARGETS} ${sensor_msgs_TARGETS})
# Another component in the same process may bring its own ggml: keep the symbols of ours private.
target_link_options(jepa_ros_nodes PRIVATE LINKER:--exclude-libs,ALL)
rclcpp_components_register_node(jepa_ros_nodes PLUGIN jepa_ros::EmbedNode EXECUTABLE embed_node)
rclcpp_components_register_node(jepa_ros_nodes PLUGIN jepa_ros::PlannerNode EXECUTABLE planner_node)

install(TARGETS jepa_ros_nodes LIBRARY DESTINATION lib)
install(DIRECTORY launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_gtest(test_image test/test_image.cpp)
  target_include_directories(test_image PRIVATE src)
  target_link_libraries(test_image ${sensor_msgs_TARGETS})
  ament_add_gtest(test_worker test/test_worker.cpp)
  target_include_directories(test_worker PRIVATE src)
  # Skips its end-to-end cases unless JEPA_ROS_TEST_* name the models and reference tools.
  ament_add_pytest_test(test_nodes test/test_nodes.py TIMEOUT 600
    ENV JEPA_ROS_BIN_DIR=${CMAKE_CURRENT_BINARY_DIR}
    APPEND_LIBRARY_DIRS ${CMAKE_CURRENT_BINARY_DIR})
endif()

ament_package()
