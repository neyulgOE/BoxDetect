cmake_minimum_required(VERSION 3.18)
project(DepalletizingCore VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Tùy chọn bật/tắt module
option(ENABLE_ONNXRUNTIME "Enable ONNX Runtime inference" ON)
option(ENABLE_REALSENSE   "Build with Intel RealSense D435if & .bag support" ON)
option(ENABLE_MUJOCO      "Build MuJoCo C++17 on-the-fly 3D generator & closed-loop simulator" ON)
option(ENABLE_GUI         "Build Qt5 2D/3D visualization app" ON)
option(BUILD_TESTS        "Build unit tests" ON)

# Thư viện cốt lõi bắt buộc
find_package(OpenCV REQUIRED COMPONENTS core imgproc calib3d highgui imgcodecs)
find_package(Eigen3 3.3 REQUIRED NO_MODULE)
find_package(yaml-cpp REQUIRED)

# Thư viện lõi thuật toán (không phụ thuộc GUI hay MuJoCo runtime)
add_library(depallet_core STATIC
    src/frame_source.cpp
    src/normal_estimator.cpp
    src/geo_feature_extractor.cpp
    src/onnx_segmenter.cpp
    src/geometric_segmenter.cpp
    src/hybrid_segmenter.cpp
    src/obb_ransac.cpp
    src/height_tracker.cpp
    src/depallet_planner.cpp
    src/pipeline.cpp
    # Tiện ích sinh layout + chiếu 3D giải tích + nhiễu D435if thuần C++17
    src/sim/pallet_packer.cpp
    src/sim/d435_noise_model.cpp
    src/sim/analytical_projector.cpp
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

set(PROJECT_RPATHS "")

# Cấu hình ONNX Runtime (tự nhận diện ../libs/onnxruntime độc lập)
if(ENABLE_ONNXRUNTIME)
    set(ONNXRUNTIME_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../libs/onnxruntime" CACHE PATH "Path to ONNX Runtime root directory")
    find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
        HINTS ${ONNXRUNTIME_ROOT}/include /usr/local/include/onnxruntime /usr/include/onnxruntime
    )
    find_library(ONNXRUNTIME_LIB onnxruntime
        HINTS ${ONNXRUNTIME_ROOT}/lib ${ONNXRUNTIME_ROOT} /usr/local/lib /usr/lib
    )
    if(NOT ONNXRUNTIME_INCLUDE_DIR OR NOT ONNXRUNTIME_LIB)
        message(FATAL_ERROR "ONNX Runtime not found. Expected in ${ONNXRUNTIME_ROOT}")
    endif()
    get_filename_component(ORT_LIB_DIR ${ONNXRUNTIME_LIB} DIRECTORY)
    list(APPEND PROJECT_RPATHS "${ORT_LIB_DIR}")
    target_include_directories(depallet_core PUBLIC ${ONNXRUNTIME_INCLUDE_DIR})
    target_link_libraries(depallet_core PUBLIC ${ONNXRUNTIME_LIB})
    target_compile_definitions(depallet_core PUBLIC WITH_ONNXRUNTIME)
endif()

# Module cảm biến RealSense D435if & đọc file .bag
if(ENABLE_REALSENSE)
    find_package(realsense2 REQUIRED)
    target_sources(depallet_core PRIVATE src/camera_d435.cpp)
    target_link_libraries(depallet_core PUBLIC realsense2::realsense2)
    target_compile_definitions(depallet_core PUBLIC WITH_REALSENSE)
endif()

# Module mô phỏng vật lý MuJoCo C++17 (thuần CPU/RAM, không phụ thuộc OpenGL)
if(ENABLE_MUJOCO)
    set(MUJOCO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../libs/mujoco" CACHE PATH "Path to MuJoCo C SDK root directory")
    find_path(MUJOCO_INCLUDE_DIR mujoco/mujoco.h
        HINTS ${MUJOCO_ROOT}/include /usr/local/include /opt/mujoco/include
    )
    find_library(MUJOCO_LIB mujoco
        HINTS ${MUJOCO_ROOT}/lib /usr/local/lib /opt/mujoco/lib
    )
    if(NOT MUJOCO_INCLUDE_DIR OR NOT MUJOCO_LIB)
        message(FATAL_ERROR "MuJoCo C SDK not found. Expected in ${MUJOCO_ROOT}")
    endif()
    get_filename_component(MJ_LIB_DIR ${MUJOCO_LIB} DIRECTORY)
    list(APPEND PROJECT_RPATHS "${MJ_LIB_DIR}")

    add_library(depallet_mujoco STATIC src/sim/mujoco_physics_env.cpp)
    target_include_directories(depallet_mujoco PUBLIC ${MUJOCO_INCLUDE_DIR})
    target_link_libraries(depallet_mujoco PUBLIC depallet_core ${MUJOCO_LIB})

    # Shared library cho Python PyTorch DataLoader gọi sinh cảnh 3D On-The-Fly trong RAM
    add_library(depallet_sim_gen SHARED src/sim/sim_c_api.cpp)
    target_link_libraries(depallet_sim_gen PRIVATE depallet_mujoco)
    set_target_properties(depallet_sim_gen PROPERTIES
        BUILD_RPATH "${PROJECT_RPATHS}"
        INSTALL_RPATH "${PROJECT_RPATHS}"
    )

    # Vòng lặp kiểm thử khép kín 100 kịch bản -> CSV
    add_executable(depallet_sim_loop src/sim/main_sim_loop.cpp)
    target_link_libraries(depallet_sim_loop PRIVATE depallet_mujoco)
    set_target_properties(depallet_sim_loop PROPERTIES BUILD_RPATH "${PROJECT_RPATHS}")
endif()

# Chương trình chạy CLI (test trên dataset ảnh hoặc file .bag)
add_executable(depallet_cli src/main_cli.cpp)
target_link_libraries(depallet_cli PRIVATE depallet_core)
set_target_properties(depallet_cli PROPERTIES BUILD_RPATH "${PROJECT_RPATHS}")

# Ứng dụng giao diện Qt5 + QOpenGLWidget (tùy chọn)
if(ENABLE_GUI)
    find_package(Qt5 REQUIRED COMPONENTS Widgets OpenGL)
    find_package(OpenGL REQUIRED COMPONENTS OpenGL)
    set(CMAKE_AUTOMOC ON)
    add_executable(depallet_gui ui_qt5/main_gui.cpp ui_qt5/main_window.cpp)
    target_link_libraries(depallet_gui PRIVATE depallet_core Qt5::Widgets Qt5::OpenGL OpenGL::GL)
    if(ENABLE_MUJOCO)
        target_link_libraries(depallet_gui PRIVATE depallet_mujoco)
        target_compile_definitions(depallet_gui PRIVATE WITH_MUJOCO)
    endif()
    set_target_properties(depallet_gui PROPERTIES
        OUTPUT_NAME "BoxDetect"
        BUILD_RPATH "${PROJECT_RPATHS}"
    )
endif()

# Unit Tests (tự động dùng mini_gtest.hpp nếu hệ thống chưa cài libgtest-dev)
if(BUILD_TESTS)
    enable_testing()
    find_package(GTest QUIET)
    add_executable(test_geometry
        tests/test_obb_ransac.cpp
        tests/test_planner.cpp
        tests/test_sim_utils.cpp
        tests/test_hybrid_segmenter.cpp
    )
    if(GTest_FOUND)
        target_link_libraries(test_geometry PRIVATE depallet_core GTest::gtest_main)
    else()
        target_link_libraries(test_geometry PRIVATE depallet_core)
        target_compile_definitions(test_geometry PRIVATE USE_MINI_GTEST)
    endif()
    set_target_properties(test_geometry PROPERTIES BUILD_RPATH "${PROJECT_RPATHS}")
    add_test(NAME GeometryAndPlannerTests COMMAND test_geometry)
endif()
