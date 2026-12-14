cmake_minimum_required(VERSION 3.24)

# SM120 only. Set before project() so CMake does not add its own -arch flag.
set(CMAKE_CUDA_ARCHITECTURES OFF)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

project(throttle_gemm LANGUAGES CXX CUDA)

# Build (parallelism stays at MAX_JOBS, 2 in the current container, never above 4):
#   cmake -S . -B build -G Ninja && cmake --build build -j"${MAX_JOBS:-2}"

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

find_package(CUDAToolkit REQUIRED)

set(CUTLASS_PATH "$ENV{CUTLASS_PATH}" CACHE PATH "CUTLASS checkout")
if(NOT CUTLASS_PATH)
  set(CUTLASS_PATH /opt/cutlass)
endif()

option(THROTTLE_TIMING "Per-phase %clock64 instrumentation in gemm mode" OFF)

add_executable(throttle_bench
  src/main.cpp
  src/kernel_micro.cu
  src/kernel_cutlass.cu
)
# N0: same driver, GEMM kernel from include/N0/ (src/kernel_n0.cu) instead of include/throttled/.
#   cmake --build build_n0 --target n0_bench
add_executable(n0_bench EXCLUDE_FROM_ALL
  src/main.cpp
  src/kernel_micro.cu
  src/kernel_n0.cu
)
target_compile_definitions(n0_bench PRIVATE TG_N0=1)
# N1: N0 plus the wave alignment start modes (include/N1/, src/kernel_n1.cu). Same driver options as n0_bench.
#   cmake -S . -B build_n1 -G Ninja && cmake --build build_n1 --target n1_bench -j2
add_executable(n1_bench EXCLUDE_FROM_ALL
  src/main.cpp
  src/kernel_micro.cu
  src/kernel_n1.cu
)
target_compile_definitions(n1_bench PRIVATE TG_N0=1)
foreach(tgt throttle_bench n0_bench n1_bench)
target_include_directories(${tgt} PRIVATE
  include
  ${CUTLASS_PATH}/include
  ${CUTLASS_PATH}/tools/util/include
)
target_compile_options(${tgt} PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-gencode=arch=compute_120a,code=sm_120a;-lineinfo;--expt-relaxed-constexpr>
)
endforeach()
# Default G2S issue mode of gemm mode when --stagger is not given (0 = unmodified CUTLASS path).
# Example: cmake -S . -B build -G Ninja -DTG_DEFAULT_STAGGER=2006
set(TG_DEFAULT_STAGGER 0 CACHE STRING "default --stagger value compiled into throttle_bench")
find_library(NVML_LIB NAMES nvidia-ml libnvidia-ml.so.1 REQUIRED)
foreach(tgt throttle_bench n0_bench n1_bench)
target_compile_definitions(${tgt} PRIVATE TG_DEFAULT_STAGGER=${TG_DEFAULT_STAGGER})
if(THROTTLE_TIMING)
  target_compile_definitions(${tgt} PRIVATE THROTTLE_TIMING=1)
endif()
target_link_libraries(${tgt} PRIVATE CUDA::cudart CUDA::cublas ${NVML_LIB} pthread)
endforeach()
