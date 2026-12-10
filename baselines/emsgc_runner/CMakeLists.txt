cmake_minimum_required(VERSION 3.16)
project(emsgc_evimo2_runner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Conda environment with Eigen, OpenCV, GSL, yaml-cpp, glog, Boost headers
if(DEFINED ENV{EMSGC_CONDA_PREFIX})
  list(PREPEND CMAKE_PREFIX_PATH "$ENV{EMSGC_CONDA_PREFIX}")
elseif(EXISTS "/home/pawsooon/miniconda3/envs/emsgc_bench")
  list(PREPEND CMAKE_PREFIX_PATH "/home/pawsooon/miniconda3/envs/emsgc_bench")
endif()

find_package(Threads REQUIRED)
find_package(OpenCV REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)
find_package(glog REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GSL REQUIRED gsl)

set(EMSGC_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../emsgc")
set(PROJECT_CPP_INCLUDE "${CMAKE_CURRENT_SOURCE_DIR}/../../cpp/include")

set(EMSGC_CORE_SOURCES
  "${EMSGC_ROOT}/src/container/PerspectiveCamera.cpp"
  "${EMSGC_ROOT}/src/core/event_motion_segmentation.cpp"
  "${EMSGC_ROOT}/src/core/image_warped_events.cpp"
  "${EMSGC_ROOT}/src/core/optim_contrast_gsl.cpp"
  "${EMSGC_ROOT}/src/core/numerical_deriv.cpp"
  "${EMSGC_ROOT}/src/core/optimizeLabels.cpp"
  "${EMSGC_ROOT}/src/core/optimizeModels.cpp"
  "${EMSGC_ROOT}/third-party/gco/GCoptimization.cpp"
  "${EMSGC_ROOT}/third-party/gco/graph.cpp"
  "${EMSGC_ROOT}/third-party/gco/LinkedBlockList.cpp"
  "${EMSGC_ROOT}/third-party/gco/maxflow.cpp"
)

add_library(emsgc_upstream STATIC ${EMSGC_CORE_SOURCES})
target_include_directories(emsgc_upstream PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/ros_shim"
  "${EMSGC_ROOT}/include"
  "${EMSGC_ROOT}/third-party/gco"
  "${EMSGC_ROOT}/third-party/delaunator/include"
  ${OpenCV_INCLUDE_DIRS}
  ${GSL_INCLUDE_DIRS}
)
target_compile_options(emsgc_upstream PRIVATE -O3 -Wno-deprecated-declarations -Wno-sign-compare -Wno-unused-variable -Wno-reorder)
target_link_libraries(emsgc_upstream PUBLIC
  Eigen3::Eigen
  ${OpenCV_LIBS}
  yaml-cpp::yaml-cpp
  glog::glog
  ${GSL_LIBRARIES}
  Threads::Threads
)
target_link_directories(emsgc_upstream PUBLIC ${GSL_LIBRARY_DIRS})

add_executable(emsgc_evimo2_runner emsgc_evimo2_runner.cpp)
target_include_directories(emsgc_evimo2_runner PRIVATE
  "${PROJECT_CPP_INCLUDE}"
)
target_compile_options(emsgc_evimo2_runner PRIVATE -O3)
target_link_libraries(emsgc_evimo2_runner PRIVATE emsgc_upstream)

# Embed RPATH so the binary runs without manually setting LD_LIBRARY_PATH
set_target_properties(emsgc_evimo2_runner PROPERTIES
  BUILD_RPATH "${CMAKE_PREFIX_PATH}/lib"
  INSTALL_RPATH "${CMAKE_PREFIX_PATH}/lib"
)
