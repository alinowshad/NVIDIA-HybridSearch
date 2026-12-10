cmake_minimum_required(VERSION 3.20)
project(navix_gpu_filtered_search LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES 86)
endif()

find_package(CUDAToolkit REQUIRED)

set(COMMON_NAVIX_DEFS
  _GLIBCXX_STD_FUNCTION_H=1
  NAVIX_ENABLED=1
  NAVIX_HOIST_TAG_BASE=1
  NAVIX_PACKED12_TAG_SIG=1
  NAVIX_TOP_M_CUTOFF=1
  NAVIX_ADAPTIVE_BUDGET=1
  NAVIX_FAST_SORT_BARRIERS=1
  NAVIX_FUSED_STAGE_BC=1
  NAVIX_WARP_SYNC_OR=1
  NAVIX_STAGE_D_OPT=1
  NAVIX_PHASE_H=1
  NAVIX_GEN_VISITED_HASH=1
  NAVIX_PERSISTENT_WORKERS=1
)

# Standalone kernel library / interface target for downstream integration
add_library(navix_kernels INTERFACE)
target_include_directories(navix_kernels INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/compat
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/neighbors/detail/cagra/jit_lto_kernels
)
target_compile_definitions(navix_kernels INTERFACE ${COMMON_NAVIX_DEFS})
target_link_libraries(navix_kernels INTERFACE CUDA::cudart)

# Arm A: Baseline monolithic persistent search binary
add_executable(search_a_corrected kernel/driver_a.cu)
target_include_directories(search_a_corrected PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/compat
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/neighbors/detail/cagra/jit_lto_kernels
)
target_compile_definitions(search_a_corrected PRIVATE ${COMMON_NAVIX_DEFS})
target_compile_options(search_a_corrected PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-extended-lambda --expt-relaxed-constexpr --maxrregcount=80>
)
target_link_libraries(search_a_corrected PRIVATE CUDA::cudart)

# Arm B: Guided leaf-seed monolithic persistent search binary
add_executable(search_b_corrected kernel/driver_b.cu)
target_include_directories(search_b_corrected PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/compat
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/neighbors/detail/cagra/jit_lto_kernels
)
target_compile_definitions(search_b_corrected PRIVATE ${COMMON_NAVIX_DEFS})
target_compile_options(search_b_corrected PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-extended-lambda --expt-relaxed-constexpr --maxrregcount=80>
)
target_link_libraries(search_b_corrected PRIVATE CUDA::cudart CUDA::cublas)

# Arm B Profiled: identical to search_b_corrected with per-stage clock64() profiling enabled
add_executable(search_b_profile kernel/driver_b.cu)
target_include_directories(search_b_profile PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/compat
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel/neighbors/detail/cagra/jit_lto_kernels
)
target_compile_definitions(search_b_profile PRIVATE ${COMMON_NAVIX_DEFS} NAVIX_PROFILE_STAGES=1)
target_compile_options(search_b_profile PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --expt-extended-lambda --expt-relaxed-constexpr --maxrregcount=80>
)
target_link_libraries(search_b_profile PRIVATE CUDA::cudart CUDA::cublas)

# Standalone fast centroid router unit test & per-phase latency benchmark
add_executable(test_fast_router kernel/test_fast_router.cu)
target_include_directories(test_fast_router PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/kernel
)
target_compile_definitions(test_fast_router PRIVATE _GLIBCXX_STD_FUNCTION_H=1)
target_compile_options(test_fast_router PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
target_link_libraries(test_fast_router PRIVATE CUDA::cudart CUDA::cublas)

# Standalone GPU CAGRA v6 graph index builder
add_executable(build_cagra_index kernel/build_cagra_index.cu)
target_compile_definitions(build_cagra_index PRIVATE _GLIBCXX_STD_FUNCTION_H=1)
target_compile_options(build_cagra_index PRIVATE
  $<$<COMPILE_LANGUAGE:CUDA>:-O3>
)
target_link_libraries(build_cagra_index PRIVATE CUDA::cudart CUDA::cublas)

# Standalone bottom-up balanced CAGRA graph partitioner (TLB-page-aligned layout)
add_executable(partition_cagra_graph kernel/partition_cagra_graph.cpp)
target_compile_options(partition_cagra_graph PRIVATE -O3)

# Fast OpenMP 1-hop & 2-hop per-tag CAGRA graph hub scorer for leaf seed selection
find_package(OpenMP)
add_executable(compute_hub_scores kernel/compute_hub_scores.cpp)
target_compile_options(compute_hub_scores PRIVATE -O3)
if(OpenMP_CXX_FOUND)
  target_link_libraries(compute_hub_scores PRIVATE OpenMP::OpenMP_CXX)
endif()
