cmake_minimum_required(VERSION 3.24)
project(sheet_guards LANGUAGES CXX)

if(NOT GUARD_OUTPUT)
  message(FATAL_ERROR "Set GUARD_OUTPUT to the repair engine directory")
endif()

# ctypes loads these modules by filename on both platforms.
add_library(trail_guard SHARED ../trailfill/trail_guard.cpp)
add_library(sheet_trail_grid SHARED sheet_trail_grid.cpp)
add_library(sheet_trail_guard SHARED sheet_trail_guard.cpp)
add_library(sheet_trail_faces SHARED sheet_trail_faces.cpp)
foreach(name IN ITEMS sheet_trail_grid sheet_trail_guard sheet_trail_faces trail_guard)
  target_compile_features(${name} PRIVATE cxx_std_17)
  set_target_properties(${name} PROPERTIES
    PREFIX "" SUFFIX ".dll"
    LIBRARY_OUTPUT_DIRECTORY "${GUARD_OUTPUT}"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${GUARD_OUTPUT}")
endforeach()
