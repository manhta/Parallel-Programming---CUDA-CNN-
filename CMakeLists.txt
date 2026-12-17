cmake_minimum_required(VERSION 3.18)

# Dự án chỉ hỗ trợ CXX và CUDA
project(CNN_Scratch_CUDA_Pure VERSION 1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
endif()

# Tìm CUDA Toolkit (Chỉ dùng CUDA Runtime)
find_package(CUDAToolkit REQUIRED)

# Nạp tất cả tệp nguồn trong src/ và include/ (loại trừ file test riêng khỏi target chính)
file(GLOB_RECURSE SOURCES src/*.cu)
list(REMOVE_ITEM SOURCES "${CMAKE_CURRENT_SOURCE_DIR}/src/test.cu")
file(GLOB_RECURSE HEADERS include/*.cuh)

add_executable(cnn_cuda_pure ${SOURCES} ${HEADERS}
    src/ReLU.cu)

target_include_directories(cnn_cuda_pure PUBLIC 
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CUDAToolkit_INCLUDE_DIRS}
)

# Chỉ liên kết với CUDA Runtime
target_link_libraries(cnn_cuda_pure PRIVATE 
    CUDA::cudart
)

# Cấu hình cờ biên dịch tối ưu cho NVCC
target_compile_options(cnn_cuda_pure PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:
        --use_fast_math
        -O3
        -lineinfo
    >
    $<$<COMPILE_LANGUAGE:CXX>:
        -O3
        -Wall
    >
)

# Target test độc lập cho MNISTLoader (dùng OpenCV để hiển thị ảnh kiểm chứng)
find_package(OpenCV QUIET)
if(OpenCV_FOUND)
    add_executable(test_mnist
        src/test.cu
        src/Mnist.cu
        include/Mnist.cuh
    )
    target_include_directories(test_mnist PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
        ${OpenCV_INCLUDE_DIRS}
    )
    target_link_libraries(test_mnist PRIVATE
        CUDA::cudart
        ${OpenCV_LIBS}
    )
endif()