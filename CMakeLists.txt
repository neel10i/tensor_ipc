cmake_minimum_required(VERSION 3.16)
project(tensor_ipc VERSION 0.1.0)

# C++17 standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Include directories
include_directories(include)

# Core library
add_library(tensor_ipc_core STATIC src/tensor_header.cpp)

# Compiler warnings
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(tensor_ipc_core PRIVATE -Wall -Wextra -g)
endif()

# Tests
find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.4.0
    )
    FetchContent_MakeAvailable(Catch2)
endif()

add_executable(test_tensor_header tests/cpp/test_header.cpp)
target_link_libraries(test_tensor_header tensor_ipc_core Catch2::Catch2WithMain)

enable_testing()
add_test(NAME TensorHeaderTests COMMAND test_tensor_header) 