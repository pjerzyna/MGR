cmake_minimum_required(VERSION 3.16)
project(evimo2_pipeline VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type (Release, Debug, RelWithDebInfo)" FORCE)
endif()

option(EVIMO2_NATIVE_ARCH "Enable -march=native (e.g. ARMv8.2-A Cortex-A76 + NEON on Raspberry Pi 5)" OFF)
option(EVIMO2_ENABLE_SANITIZERS "Enable AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(EVIMO2_ENABLE_HAILO "Enable optional HailoRT C++ backend (--hailo-hef) when libhailort is installed" ON)
option(EVIMO2_BUILD_APPS "Build CLI applications (imo_detect, evimo2_viewer)" ON)
option(EVIMO2_BUILD_TESTS "Build C++17 numerical & streaming unit tests" ON)

find_package(Threads REQUIRED)

# ---------------------------------------------------------------------------
# Header-only library target (zero external dependencies, pure C++17 STL).
# Optional libhailort auto-detection for Raspberry Pi 5 + AI HAT+ (Hailo-8).
# ---------------------------------------------------------------------------
add_library(evimo2_core INTERFACE)
target_include_directories(evimo2_core INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_compile_features(evimo2_core INTERFACE cxx_std_17)
target_link_libraries(evimo2_core INTERFACE Threads::Threads)

if(EVIMO2_ENABLE_HAILO)
    find_package(HailoRT QUIET)
    if(HailoRT_FOUND AND TARGET HailoRT::libhailort)
        message(STATUS "HailoRT detected (CMake target HailoRT::libhailort) — enabling optional --hailo-hef backend")
        target_link_libraries(evimo2_core INTERFACE HailoRT::libhailort)
        target_compile_definitions(evimo2_core INTERFACE EVIMO2_ENABLE_HAILO=1)
    else()
        find_path(HAILORT_INCLUDE_DIR NAMES hailo/hailort.hpp PATHS /usr/include /usr/local/include)
        find_library(HAILORT_LIBRARY NAMES hailort PATHS /usr/lib /usr/local/lib /usr/lib/aarch64-linux-gnu /usr/lib/x86_64-linux-gnu)
        if(HAILORT_INCLUDE_DIR AND HAILORT_LIBRARY)
            message(STATUS "HailoRT detected (${HAILORT_LIBRARY}) — enabling optional --hailo-hef backend")
            target_include_directories(evimo2_core INTERFACE ${HAILORT_INCLUDE_DIR})
            target_link_libraries(evimo2_core INTERFACE ${HAILORT_LIBRARY})
            target_compile_definitions(evimo2_core INTERFACE EVIMO2_ENABLE_HAILO=1)
        else()
            message(STATUS "HailoRT not installed — building pure C++17 STL (0 NN) without --hailo-hef backend")
        endif()
    endif()
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(evimo2_core INTERFACE
        -Wall
        -Wextra
        $<$<CXX_COMPILER_ID:GNU>:-Wno-psabi>
        $<$<CONFIG:Release>:-O3 -fno-math-errno>
        $<$<CONFIG:RelWithDebInfo>:-O3 -fno-math-errno>
    )
    if(EVIMO2_NATIVE_ARCH)
        target_compile_options(evimo2_core INTERFACE -march=native)
    endif()
    if(EVIMO2_ENABLE_SANITIZERS)
        target_compile_options(evimo2_core INTERFACE -fsanitize=address,undefined -fno-omit-frame-pointer)
        target_link_options(evimo2_core INTERFACE -fsanitize=address,undefined)
    endif()
endif()

# ---------------------------------------------------------------------------
# CLI Applications
# ---------------------------------------------------------------------------
if(EVIMO2_BUILD_APPS)
    add_executable(evimo2_viewer apps/viewer/main.cpp)
    target_link_libraries(evimo2_viewer PRIVATE evimo2_core)

    add_executable(imo_detect apps/imo_detect/main.cpp)
    target_link_libraries(imo_detect PRIVATE evimo2_core)

    add_executable(hil_replay apps/hil_replay/main.cpp)
    target_link_libraries(hil_replay PRIVATE evimo2_core)
endif()

# ---------------------------------------------------------------------------
# Unit & Streaming Pipeline Tests (CTest)
# ---------------------------------------------------------------------------
if(EVIMO2_BUILD_TESTS)
    enable_testing()
    add_executable(test_numerics tests/test_numerics.cpp)
    target_link_libraries(test_numerics PRIVATE evimo2_core)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        # Nigdy nie wyłączaj assert() w testach jednostkowych nawet dla CMAKE_BUILD_TYPE=Release (-DNDEBUG)
        target_compile_options(test_numerics PRIVATE -UNDEBUG)
    endif()
    add_test(
        NAME test_numerics
        COMMAND test_numerics
        WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/..
    )
endif()
