cmake_minimum_required(VERSION 3.18)
project(avp_ops LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(_ops cpp/avp_ops.cpp)
target_compile_options(_ops PRIVATE -O3 -Wall -Wextra)
install(TARGETS _ops LIBRARY DESTINATION avp)
