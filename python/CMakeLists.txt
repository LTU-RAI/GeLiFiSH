cmake_minimum_required(VERSION 3.21)
project(gelifish_python LANGUAGES CXX)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
find_package(pybind11 CONFIG REQUIRED)

# The core of this checkout: python/ is always built from inside the repo.
add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../cpp/gelifish ${CMAKE_CURRENT_BINARY_DIR}/gelifish_core)

# One extension: the config structs, preprocessing, then a binding file per lane.  -ffp-contract=off
# comes with gelifish::gelifish.
pybind11_add_module(_core pybind/module.cpp pybind/bind_config.cpp pybind/bind_preprocess.cpp
                    pybind/bind_ground.cpp pybind/bind_mos.cpp pybind/bind_keypoints.cpp
                    pybind/bind_pipeline.cpp)
target_link_libraries(_core PRIVATE gelifish::gelifish)
target_compile_options(_core PRIVATE -O3 -Wall -Wextra)

# Beside the Python it belongs to.  Nothing writes it into the source tree: the editable install
# resolves `_core` through its own redirect and would shadow a hand-built copy.
install(TARGETS _core DESTINATION gelifish)
