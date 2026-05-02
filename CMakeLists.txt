cmake_minimum_required(VERSION 3.16)
project(SpectralStateMemoryKernel LANGUAGES CXX)

add_library(spectral_state_memory INTERFACE)
target_include_directories(spectral_state_memory INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_features(spectral_state_memory INTERFACE cxx_std_17)

enable_testing()

add_executable(spectral_state_test tests/cpp/spectral_state_test.cpp)
target_link_libraries(spectral_state_test PRIVATE spectral_state_memory)
add_test(NAME spectral_state_test COMMAND spectral_state_test)

if(MSVC)
    target_compile_options(spectral_state_test PRIVATE /W4)
else()
    target_compile_options(spectral_state_test PRIVATE -Wall -Wextra -Wpedantic)
endif()
