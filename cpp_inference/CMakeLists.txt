cmake_minimum_required(VERSION 3.16)
project(DeepfakeOnnxInference VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Find or specify ONNXRuntime path
set(ONNXRUNTIME_ROOT_DIR "/usr/local" CACHE PATH "Path to ONNX Runtime installation")

find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    PATHS ${ONNXRUNTIME_ROOT_DIR}/include
)

find_library(ONNXRUNTIME_LIBRARY onnxruntime
    PATHS ${ONNXRUNTIME_ROOT_DIR}/lib
)

# Find OpenCV for image loading & preprocessing
find_package(OpenCV REQUIRED)

include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${ONNXRUNTIME_INCLUDE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

add_executable(deepfake_engine main.cpp)

target_link_libraries(deepfake_engine
    ${ONNXRUNTIME_LIBRARY}
    ${OpenCV_LIBS}
)
