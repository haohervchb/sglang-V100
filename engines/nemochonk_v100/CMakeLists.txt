cmake_minimum_required(VERSION 3.20)
project(nemochonk_v100 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_ARCHITECTURES 70)

find_package(CUDAToolkit REQUIRED)
find_package(Threads REQUIRED)

add_executable(nemochonk_server
  src/main.cpp
  src/tekken.cpp
  src/parser.cpp
  src/safetensors.cpp
  src/kv_cache.cpp
  src/prefix_cache.cpp
  src/guided_decoder.cpp
  src/engine.cpp
  src/http_server.cpp
  src/image_preprocess.cpp
  src/unix_socket_server.cpp
  kernels/nv2_p2p.cu
  kernels/w8a16_dense.cu
  kernels/qpn4_lm_head.cu
  kernels/dcp4_dsa.cu
  kernels/mxfp4_moe.cu
  kernels/flash_dense_d256.cu
  kernels/nemochonk_ops.cu
  kernels/pixtral_vit.cu
)

target_include_directories(nemochonk_server PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_options(nemochonk_server PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native -Wall -Wextra -Wno-unused-parameter>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math -Wno-deprecated-gpu-targets -diag-suppress=177>
)
target_link_libraries(nemochonk_server PRIVATE
  CUDA::cudart
  CUDA::cublas
  CUDA::cublasLt
  Threads::Threads
  dl
)

# Shared C-ABI library for commercial gateway (native C++ PCRE2-JIT Tekken v15 tokenizer, zero GIL!)
add_library(tekken SHARED
  src/tekken.cpp
  src/tekken_c_api.cpp
)
target_include_directories(tekken PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(tekken PRIVATE -O3 -march=native -fPIC -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(tekken PRIVATE dl)

# Offline CPU unit tests for GuidedDecoder (Mistral Tekken v15), PrefixCache, KvSwapPool & RepetitionBreaker
add_executable(test_guided_and_guards
  tests/test_guided_and_guards.cpp
  src/tekken.cpp
  src/guided_decoder.cpp
  src/prefix_cache.cpp
)
target_include_directories(test_guided_and_guards PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/third_party
)
target_compile_options(test_guided_and_guards PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter)
target_link_libraries(test_guided_and_guards PRIVATE Threads::Threads dl)
