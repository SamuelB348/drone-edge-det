cmake_minimum_required(VERSION 3.16)
project(drone-edge-det CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(GTest REQUIRED)
find_package(onnxruntime REQUIRED)

enable_testing()

add_library(detection
    src/letterbox.cpp
    src/channels.cpp
    src/preprocess.cpp
    src/decode.cpp
    src/nms.cpp
    src/postprocess.cpp
)
target_include_directories(detection PUBLIC include/)
target_link_libraries(detection PUBLIC ${OpenCV_LIBS})
target_compile_options(detection PRIVATE -Wall -Wextra -Wconversion)

add_library(onnx_backend src/run_model.cpp)
target_include_directories(onnx_backend PUBLIC include/)
target_link_libraries(onnx_backend PUBLIC onnxruntime::onnxruntime)
target_compile_options(onnx_backend PRIVATE -Wall -Wextra -Wconversion)

include(GoogleTest)
add_executable(unit_tests 
    tests/test_letterbox.cpp
    tests/test_channels.cpp
    tests/test_decode.cpp
    tests/test_nms.cpp
    tests/test_postprocess.cpp
)

target_link_libraries(unit_tests PRIVATE GTest::gtest GTest::gtest_main detection)
gtest_discover_tests(unit_tests)

add_executable(inspect_model src/inspect_model.cpp)
target_link_libraries(inspect_model PRIVATE onnxruntime::onnxruntime)
target_compile_options(inspect_model PRIVATE -Wall -Wextra)

add_executable(detect src/detect.cpp)
target_link_libraries(detect PRIVATE detection onnx_backend)
target_compile_options(detect PRIVATE -Wall -Wextra)

add_executable(evaluate_folder src/evaluate_folder.cpp)
target_link_libraries(evaluate_folder PRIVATE detection onnx_backend)
target_compile_options(evaluate_folder PRIVATE -Wall -Wextra)



