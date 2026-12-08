cmake_minimum_required(VERSION 3.14)
project(kvq_bench LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    add_compile_options(/O2)
else()
    add_compile_options(-O3)
endif()

add_executable(bench_kv core_cpp/bench_main.cpp)
target_include_directories(bench_kv PRIVATE core_cpp/include)
