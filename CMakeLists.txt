cmake_minimum_required(VERSION 3.0.2)
project(dx_local_planner)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_compile_options(-Wall -Wextra -Wpedantic)

find_package(catkin REQUIRED COMPONENTS
  roscpp
  mbf_costmap_core
  mbf_msgs
  costmap_2d
  pluginlib
  dynamic_reconfigure
  tf2
  tf2_ros
  tf2_geometry_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  rm_msgs
  dx_global_planner
)
find_package(Eigen3 REQUIRED)
find_package(OsqpEigen REQUIRED)

## 动态调参: 由 cfg/DxLocalPlanner.cfg 生成 Config 头与参数描述文件
generate_dynamic_reconfigure_options(
  cfg/DxLocalPlanner.cfg
)

catkin_package(
  INCLUDE_DIRS include
  LIBRARIES ${PROJECT_NAME}
  CATKIN_DEPENDS
    roscpp
    mbf_costmap_core
    mbf_msgs
    costmap_2d
    pluginlib
    tf2
    tf2_ros
    geometry_msgs
    nav_msgs
    rm_msgs
    dynamic_reconfigure
)

add_library(${PROJECT_NAME} SHARED
  src/mpc_wrapper.cpp
  src/dx_local_planner.cpp
)

add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}_gencfg ${catkin_EXPORTED_TARGETS})

target_include_directories(${PROJECT_NAME} PUBLIC
  ${catkin_INCLUDE_DIRS}
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${EIGEN3_INCLUDE_DIRS}
)

set(HMPC_LINK_LIBS "")
foreach(_lib ${catkin_LIBRARIES})
  if(NOT _lib MATCHES "dx_global_planner")
    list(APPEND HMPC_LINK_LIBS ${_lib})
  endif()
endforeach()

target_link_libraries(${PROJECT_NAME}
  ${HMPC_LINK_LIBS}
        OsqpEigen::OsqpEigen
)

set_target_properties(${PROJECT_NAME} PROPERTIES
    BUILD_WITH_INSTALL_RPATH TRUE
    INSTALL_RPATH_USE_LINK_PATH TRUE
)

install(TARGETS ${PROJECT_NAME}
  ARCHIVE DESTINATION lib
  LIBRARY DESTINATION lib
  RUNTIME DESTINATION bin
)

install(DIRECTORY include/
  DESTINATION include
)

# pluginlib 插件描述文件：装在 share 目录，package.xml 的 export 靠它定位插件
install(FILES dx_local_planner.xml
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
