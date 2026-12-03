cmake_minimum_required(VERSION 3.18)
project(DepalletizingCore VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Tùy chọn bật/tắt module để dễ build trên máy không gắn sẵn camera, ONNX hoặc GUI
option(ENABLE_ONNXRUNTIME "Enable ONNX Runtime inference" ON)
option(ENABLE_REALSENSE   "Build with Intel RealSense D435if support" OFF)
option(ENABLE_GUI         "Build Qt5 2D/3D visualization app" OFF)
option(BUILD_TESTS        "Build GoogleTest unit tests" ON)

# Thư viện cốt lõi bắt buộc
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d highgui)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)

# Thư viện lõi thuật toán (không phụ thuộc GUI)
add_library(depallet_core STATIC
    src/frame_source.cpp
    src/normal_estimator.cpp
    src/onnx_segmenter.cpp
    src/obb_ransac.cpp
    src/height_tracker.cpp
    src/depallet_planner.cpp
    src/pipeline.cpp
)

target_include_directories(depallet_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(depallet_core
    PUBLIC
        Eigen3::Eigen
        ${OpenCV_LIBS}
        yaml-cpp
)

target_compile_options(depallet_core PRIVATE
    $<$<CXX_COMPILER_ID:GNU,Clang>:-Wall -Wextra -O3 -march=native>
    $<$<CXX_COMPILER_ID:MSVC>:/W4 /O2>
)

# Cấu hình ONNX Runtime (truyền qua -DONNXRUNTIME_ROOT=... khi chạy cmake)
if(ENABLE_ONNXRUNTIME)
    set(ONNXRUNTIME_ROOT "" CACHE PATH "Path to ONNX Runtime root directory")
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS ${ONNXRUNTIME_ROOT}/include /usr/local/include/onnxruntime /usr/include/onnxruntime
    )
    find_library(ONNXRUNTIME_LIB onnxruntime
        HINTS ${ONNXRUNTIME_ROOT}/lib /usr/local/lib /usr/lib
    )
    if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
        message(FATAL_ERROR "ONNX Runtime not found. Set -DONNXRUNTIME_ROOT=/path/to/onnxruntime or pass -DENABLE_ONNXRUNTIME=OFF")
    endif()
    target_include_directories(depallet_core PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(depallet_core PUBLIC ${ONNXRUNTIME_LIB})
    target_compile_definitions(depallet_core PUBLIC WITH_ONNXRUNTIME)
endif()

# Module cảm biến RealSense D435if (tùy chọn)
if(ENABLE_REALSENSE)
    find_package(realsense2 REQUIRED)
    target_sources(depallet_core PRIVATE src/camera_d435.cpp)
    target_link_libraries(depallet_core PUBLIC realsense2::realsense2)
    target_compile_definitions(depallet_core PUBLIC WITH_REALSENSE)
endif()

# Chương trình chạy CLI (test trên dataset ảnh/MuJoCo)
add_executable(depallet_cli src/main_cli.cpp)
target_link_libraries(depallet_cli PRIVATE depallet_core)

# Ứng dụng giao diện Qt5 (tùy chọn)
if(ENABLE_GUI)
    find_package(Qt5 REQUIRED COMPONENTS Widgets OpenGL)
    set(CMAKE_AUTOMOC ON)
    add_executable(depallet_gui ui_qt5/main_gui.cpp ui_qt5/main_window.cpp)
    target_link_libraries(depallet_gui PRIVATE depallet_core Qt5::Widgets Qt5::OpenGL)
endif()

# Unit Tests
if(BUILD_TESTS)
    enable_testing()
    find_package(GTest REQUIRED)
    add_executable(test_geometry tests/test_obb_ransac.cpp tests/test_planner.cpp)
    target_link_libraries(test_geometry PRIVATE depallet_core GTest::gtest_main)
    add_test(NAME GeometryAndPlannerTests COMMAND test_geometry)
endif()
