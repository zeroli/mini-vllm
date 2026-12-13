cmake_minimum_required(VERSION 3.16)
project(mini_vllm LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_library(minivllm INTERFACE)
target_include_directories(minivllm INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(minivllm_tests tests/main.cpp tests/tokenizer_sampler_test.cpp tests/model_test.cpp tests/paged_cache_test.cpp tests/prefix_cache_test.cpp tests/engine_test.cpp)
target_link_libraries(minivllm_tests PRIVATE minivllm)

add_executable(minivllm_cli src/main.cpp)
target_link_libraries(minivllm_cli PRIVATE minivllm)

enable_testing()
add_test(NAME minivllm_tests COMMAND minivllm_tests)
