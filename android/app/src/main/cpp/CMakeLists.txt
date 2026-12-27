cmake_minimum_required(VERSION 3.22)
project(g8 CXX)

add_library(g8 SHARED jni.cpp)
target_include_directories(g8 PRIVATE ${CMAKE_SOURCE_DIR}/../../../../..)
target_compile_features(g8 PRIVATE cxx_std_20)
target_compile_options(g8 PRIVATE -O3 -march=armv8.2-a+dotprod+fp16 -Wall -Wextra)
target_link_libraries(g8 PRIVATE log)
