cmake_minimum_required(VERSION 3.21)
project(gelifish VERSION 1.0.2 LANGUAGES CXX)

# GeLiFiSH's core: every lane, header-only, no Python.  Use it with
#   add_subdirectory(<this folder>)          (e.g. a git submodule), or
#   find_package(gelifish)                   (after `cmake --install`),
# then target_link_libraries(<target> gelifish::gelifish).
option(GELIFISH_INSTALL "Generate the install rules" ${PROJECT_IS_TOP_LEVEL})

# Eigen: the ground plane least squares and the keypoint shapes.
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
# OpenMP, optional: the voxel memory, the ring's votes and the keypoint shapes split over
# OMP_NUM_THREADS; the results do not depend on it.
find_package(OpenMP QUIET COMPONENTS CXX)

add_library(gelifish INTERFACE)
add_library(gelifish::gelifish ALIAS gelifish)
target_compile_features(gelifish INTERFACE cxx_std_17)
target_include_directories(gelifish INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(gelifish INTERFACE Eigen3::Eigen)
# The version the startup banner prints (gelifish::version()), as vMAJOR.MINOR.PATCH.
target_compile_definitions(gelifish INTERFACE GELIFISH_VERSION="v${PROJECT_VERSION}")
if(OpenMP_CXX_FOUND)
  target_link_libraries(gelifish INTERFACE OpenMP::OpenMP_CXX)
endif()
# No fused multiply-add: its intermediate precision differs from the separate operations numpy
# performs, and the headers compile in the consumer's translation units, so the flag travels with
# the target (a consumer built with -march=native would otherwise contract).  -ffast-math stays off
# for the same reason.
target_compile_options(gelifish INTERFACE $<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>)

if(GELIFISH_INSTALL)
  include(GNUInstallDirs)
  include(CMakePackageConfigHelpers)
  set(GELIFISH_OPENMP ${OpenMP_CXX_FOUND})
  install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(TARGETS gelifish EXPORT gelifishTargets)
  install(EXPORT gelifishTargets NAMESPACE gelifish::
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gelifish)
  configure_package_config_file(cmake/gelifishConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/gelifishConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gelifish)
  write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/gelifishConfigVersion.cmake
    COMPATIBILITY SameMinorVersion ARCH_INDEPENDENT)
  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/gelifishConfig.cmake
                ${CMAKE_CURRENT_BINARY_DIR}/gelifishConfigVersion.cmake
          DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/gelifish)
endif()
