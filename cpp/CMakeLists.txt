cmake_minimum_required(VERSION 3.16)
project(drone-edge-det CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc)
find_package(GTest REQUIRED)
find_package(onnxruntime REQUIRED)

enable_testing()

add_library(letterbox src/letterbox.cpp)
target_include_directories(letterbox PUBLIC include/)
target_link_libraries(letterbox PUBLIC ${OpenCV_LIBS})
target_compile_options(letterbox PRIVATE -Wall -Wextra)

include(GoogleTest)
add_executable(test_letterbox tests/test_letterbox.cpp)
target_link_libraries(test_letterbox PRIVATE GTest::gtest GTest::gtest_main letterbox)
gtest_discover_tests(test_letterbox)

add_executable(inspect_model src/inspect_model.cpp)
target_link_libraries(inspect_model PRIVATE onnxruntime::onnxruntime)
target_compile_options(inspect_model PRIVATE -Wall -Wextra)



