cmake_minimum_required(VERSION 3.16)
project(gelifish_ros LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)

# The core of this checkout (header-only, gelifish::gelifish; -ffp-contract=off comes with it).
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../cpp/gelifish ${CMAKE_CURRENT_BINARY_DIR}/gelifish_core)

add_library(gelifish_component SHARED src/gelifish_node.cpp)
target_compile_features(gelifish_component PUBLIC cxx_std_17)
target_compile_options(gelifish_component PRIVATE -Wall -Wextra)
target_link_libraries(gelifish_component
  gelifish::gelifish
  rclcpp::rclcpp
  rclcpp_components::component
  ${sensor_msgs_TARGETS}
  ${geometry_msgs_TARGETS}
  ${visualization_msgs_TARGETS}
  ${diagnostic_msgs_TARGETS}
  tf2::tf2
  tf2_ros::tf2_ros)
rclcpp_components_register_node(gelifish_component
  PLUGIN "gelifish_ros::GelifishNode"
  EXECUTABLE gelifish_node)

install(TARGETS gelifish_component
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY launch config rviz DESTINATION share/${PROJECT_NAME})
# The monitor, with the Python package's table module beside it (standard library only: no pip install needed).
install(PROGRAMS scripts/monitor.py DESTINATION lib/${PROJECT_NAME} RENAME monitor)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../python/gelifish/table.py DESTINATION lib/${PROJECT_NAME}
  RENAME gelifish_table.py)

ament_package()
