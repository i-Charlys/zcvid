cmake_minimum_required(VERSION 3.20)
project(zcvid VERSION 0.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

string(COMPARE EQUAL "${CMAKE_SOURCE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}" _zcvid_is_top_level)
option(ZCVID_BUILD_TESTS "Build zcvid CTest suite" ${_zcvid_is_top_level})
option(ZCVID_BUILD_BENCH "Build zcvid latent hybrid benchmark" ${_zcvid_is_top_level})

include(GNUInstallDirs)

add_library(zcvid INTERFACE)
add_library(zcvid::zcvid ALIAS zcvid)
target_include_directories(zcvid INTERFACE
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

install(TARGETS zcvid EXPORT zcvidTargets)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/
        DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
        FILES_MATCHING PATTERN "*.h")
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/shaders/
        DESTINATION ${CMAKE_INSTALL_DATADIR}/zcvid/shaders
        FILES_MATCHING PATTERN "*.hlsl" PATTERN "*.wgsl" PATTERN "*.cu")

set(ZCVID_SIMD "AUTO" CACHE STRING "AUTO|PORTABLE|AVX2|NEON|SCALAR")
set_property(CACHE ZCVID_SIMD PROPERTY STRINGS AUTO PORTABLE AVX2 NEON SCALAR)
string(TOUPPER "${ZCVID_SIMD}" _zcvid_simd_mode)

set(ZCVID_SIMD_FLAGS "")
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(_zcvid_is_x86_64 TRUE)
else()
  set(_zcvid_is_x86_64 FALSE)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i[3-6]86|x86)$")
  set(_zcvid_is_x86 TRUE)
else()
  set(_zcvid_is_x86 FALSE)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm|armv7)" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|ARM64|aarch64)$")
  set(_zcvid_is_arm32 TRUE)
else()
  set(_zcvid_is_arm32 FALSE)
endif()

if(_zcvid_simd_mode STREQUAL "PORTABLE" OR _zcvid_simd_mode STREQUAL "SCALAR")
  if(NOT MSVC AND _zcvid_is_x86)
    set(ZCVID_SIMD_FLAGS "-mno-avx2")
  endif()
elseif(_zcvid_simd_mode STREQUAL "AVX2")
  if(_zcvid_is_x86_64)
    if(MSVC)
      set(ZCVID_SIMD_FLAGS "/arch:AVX2")
    else()
      set(ZCVID_SIMD_FLAGS "-mavx2")
    endif()
  endif()
elseif(_zcvid_simd_mode STREQUAL "NEON")
  if(NOT MSVC AND _zcvid_is_arm32)
    set(ZCVID_SIMD_FLAGS "-mfpu=neon")
  endif()
elseif(_zcvid_simd_mode STREQUAL "AUTO")
  set(_zcvid_host_has_avx2 FALSE)
  if(NOT CMAKE_CROSSCOMPILING AND _zcvid_is_x86_64)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND EXISTS "/proc/cpuinfo")
      file(STRINGS "/proc/cpuinfo" _zcvid_avx2_lines REGEX "^flags[ \t]*:.*[ \t]avx2([ \t]|$)")
      if(_zcvid_avx2_lines)
        set(_zcvid_host_has_avx2 TRUE)
      endif()
    elseif(APPLE)
      execute_process(COMMAND sysctl -n hw.optional.avx2_0 OUTPUT_VARIABLE _zcvid_mac_avx2 OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
      if(_zcvid_mac_avx2 STREQUAL "1")
        set(_zcvid_host_has_avx2 TRUE)
      endif()
    elseif(WIN32)
      include(CheckCSourceRuns)
      check_c_source_runs("
        #include <intrin.h>
        int main(void) {
          int info[4] = {0};
          __cpuid(info, 0);
          if (info[0] < 7) return 1;
          __cpuidex(info, 7, 0);
          return (info[1] & (1 << 5)) ? 0 : 1;
        }
      " _zcvid_win_avx2)
      if(_zcvid_win_avx2)
        set(_zcvid_host_has_avx2 TRUE)
      endif()
    endif()
  endif()
  if(NOT MSVC AND _zcvid_host_has_avx2)
    set(ZCVID_SIMD_FLAGS "-mavx2")
  elseif(_zcvid_is_x86_64)
    message(STATUS "zcvid: host CPU lacks AVX2 (or cross-compiling) — building portable x86_64 (SSE2)")
  endif()
else()
  message(FATAL_ERROR "Invalid ZCVID_SIMD='${ZCVID_SIMD}'. Expected AUTO, PORTABLE, AVX2, NEON, or SCALAR.")
endif()

if(NOT WIN32)
  find_package(Threads REQUIRED)
endif()

function(zcvid_configure_target target)
  target_link_libraries(${target} PRIVATE zcvid)
  if(NOT WIN32)
    target_link_libraries(${target} PRIVATE m Threads::Threads)
  endif()
  if(MSVC)
    target_compile_options(${target} PRIVATE /O2 /W3 /UNDEBUG /experimental:c11atomics ${ZCVID_SIMD_FLAGS})
  else()
    target_compile_options(${target} PRIVATE -O3 -UNDEBUG -Wall -Wextra ${ZCVID_SIMD_FLAGS})
  endif()
endfunction()

if(ZCVID_BUILD_TESTS)
  enable_testing()
  foreach(t IN ITEMS test_zcvid_packing test_zcvid_codec test_zcvid_proofs test_zcvid_simd_parity bench_j2_codec_tune)
    add_executable(${t} tests/${t}.c)
    zcvid_configure_target(${t})
    add_test(NAME ${t} COMMAND ${t})
  endforeach()
  if(WIN32)
    add_executable(test_zcvid_shaders tests/test_zcvid_shaders.c)
    zcvid_configure_target(test_zcvid_shaders)
    target_link_libraries(test_zcvid_shaders PRIVATE d3d11 d3dcompiler)
    target_compile_definitions(test_zcvid_shaders PRIVATE ZCVID_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME test_zcvid_shaders COMMAND test_zcvid_shaders)
  endif()
endif()

if(ZCVID_BUILD_BENCH)
  add_executable(bench_latent_hybrid tests/bench_latent_hybrid.c)
  zcvid_configure_target(bench_latent_hybrid)
endif()
