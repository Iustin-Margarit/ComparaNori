cmake_minimum_required(VERSION 3.24)
project(cnori_native VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Static MSVC runtime on Windows so the distributed .exe/.node needs zero VC++ redistributables
if(MSVC)
  set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Locate repo root (passed by build script or parent of native/)
if(NOT DEFINED CNORI_REPO_ROOT)
  get_filename_component(CNORI_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
endif()
file(TO_CMAKE_PATH "${CNORI_REPO_ROOT}" CNORI_REPO_ROOT_CMAKE)

set(NODE_API_HEADERS_DIR "${CNORI_REPO_ROOT}/node_modules/node-api-headers")
set(NODE_ADDON_API_DIR   "${CNORI_REPO_ROOT}/node_modules/node-addon-api")

include(FetchContent)

# ------------------------------------------------------------------------------
# Third-Party High-Performance Dependencies (fetched cleanly via FetchContent)
# ------------------------------------------------------------------------------
# 1. fast_float (MIT/Apache-2.0): 1+ GB/s SIMD-friendly float/double ASCII parser
set(FASTFLOAT_TEST OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
  fast_float
  GIT_REPOSITORY https://github.com/fastfloat/fast_float.git
  GIT_TAG        v8.4.0
  GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(fast_float)

# 2. laz-perf (Apache-2.0): lightweight LAS 1.0-1.4 / LAZ compression & parallel chunk decompression
#    Patched (BL-077, native/patches/lazperf-direct-input.patch): InCbStream can read a chunk
#    from memory instead of calling a std::function per byte (~10% faster LAZ decode).
set(WITH_TESTS OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)
find_package(Git REQUIRED)
FetchContent_Declare(
  lazperf
  GIT_REPOSITORY https://github.com/hobuinc/laz-perf.git
  GIT_TAG        3.4.0
  GIT_SHALLOW    TRUE
  PATCH_COMMAND  "${CMAKE_COMMAND}"
                 -DPATCH=${CMAKE_CURRENT_SOURCE_DIR}/patches/lazperf-direct-input.patch
                 -DGIT=${GIT_EXECUTABLE}
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/apply_patch.cmake
  UPDATE_DISCONNECTED TRUE
)
FetchContent_MakeAvailable(lazperf)

# ------------------------------------------------------------------------------
# Core C++20 Static Library (zero Node dependency; portable x86-64 SSE2 baseline)
# ------------------------------------------------------------------------------
set(CNORI_CORE_SOURCES
  src/core/cpuid.cpp
  src/core/checksum.cpp
  src/core/platform.cpp
  src/core/file_io.cpp
  src/core/thread_pool.cpp
  src/core/cache_budget.cpp
  src/core/gpu_adapters.cpp
  src/core/point_cloud.cpp
  src/core/synthetic.cpp
  src/core/cloud_registry.cpp
  src/core/cloud_ops.cpp
  src/simd/probe_scalar.cpp
  src/simd/probe_dispatch.cpp
  src/simd/kernels_scalar.cpp
  src/simd/kernels_dispatch.cpp
  src/simd/line_scan_scalar.cpp
  src/io/io_dispatch.cpp
  src/io/ply_io.cpp
  src/io/ascii_io.cpp
  src/io/ptx_io.cpp
  src/io/las_io.cpp
  src/io/mesh_io.cpp
  src/io/e57_pcd_io.cpp
  src/io/vector_io.cpp
  src/io/scalar_columns.cpp
  src/spatial/octree_builder.cpp
  src/spatial/gpu_tile.cpp
  src/spatial/cnori_cache.cpp
  src/spatial/cnori_store.cpp
  src/spatial/cnori_ingest.cpp
  src/spatial/kdtree.cpp
  src/spatial/bvh.cpp
  src/algo/interactive_tools.cpp
  src/algo/processing.cpp
  src/algo/segmentation_and_sf.cpp
  src/algo/registration.cpp
  src/algo/comparison.cpp
  src/algo/csf.cpp
  src/algo/raster_volume.cpp
  src/algo/reconstruction.cpp
  src/algo/ransac_facets.cpp
)

# Per-TU SIMD kernels: ONLY these translation units receive AVX2/FMA/BMI2 flags!
# Core files stay at baseline x86-64 (SSE2) so 10+ year old CPUs never hit SIGILL.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|i686|x86)$" OR MSVC)
  set(CNORI_AVX2_SOURCES
    src/simd/probe_avx2.cpp
    src/simd/kernels_avx2.cpp
    src/simd/line_scan_avx2.cpp
  )
  list(APPEND CNORI_CORE_SOURCES ${CNORI_AVX2_SOURCES})
  if(MSVC)
    set_source_files_properties(${CNORI_AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
  else()
    set_source_files_properties(${CNORI_AVX2_SOURCES} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mbmi2")
  endif()
endif()

add_library(cnori_core STATIC ${CNORI_CORE_SOURCES})
target_include_directories(cnori_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(cnori_core PUBLIC fast_float)
if(WIN32)
  target_link_libraries(cnori_core PUBLIC dxgi)  # H-20: adapter memory sizes (system DLL)
endif()

if(TARGET lazperf_s)
  target_link_libraries(cnori_core PUBLIC lazperf_s)
  target_include_directories(cnori_core PUBLIC "${lazperf_SOURCE_DIR}/cpp")
  target_compile_definitions(cnori_core PRIVATE LAZPERF_VENDORED)
elseif(TARGET lazperf)
  target_link_libraries(cnori_core PUBLIC lazperf)
  target_include_directories(cnori_core PUBLIC "${lazperf_SOURCE_DIR}/cpp")
endif()

if(MSVC)
  target_compile_options(cnori_core PRIVATE /W4 /WX /permissive- /EHsc)
  target_compile_definitions(cnori_core PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN)
  target_link_libraries(cnori_core PUBLIC psapi)
else()
  target_compile_options(cnori_core PRIVATE -Wall -Wextra -Wpedantic -Werror)
endif()

# ------------------------------------------------------------------------------
# Node-API Addon (.node) — ABI-stable N-API v9, works in both Node and Electron
# ------------------------------------------------------------------------------
if(EXISTS "${NODE_API_HEADERS_DIR}/include/node_api.h" AND EXISTS "${NODE_ADDON_API_DIR}/napi.h")
  set(CNORI_NAPI_SOURCES
    src/napi/addon.cpp
  )

  if(WIN32)
    list(APPEND CNORI_NAPI_SOURCES src/napi/win_delay_load_hook.cpp)

    # Merge node_api.def + js_native_api.def into a single import library targeting NODE.EXE
    file(READ "${NODE_API_HEADERS_DIR}/def/node_api.def" _DEF_NODE_API)
    file(READ "${NODE_API_HEADERS_DIR}/def/js_native_api.def" _DEF_JS_API)
    string(REGEX REPLACE "NAME[ \t]+NODE\\.EXE[\r\n]+EXPORTS[\r\n]+" "" _DEF_JS_EXPORTS "${_DEF_JS_API}")
    set(_COMBINED_DEF "${CMAKE_CURRENT_BINARY_DIR}/cnori_node_api.def")
    set(_NODE_API_LIB "${CMAKE_CURRENT_BINARY_DIR}/cnori_node_api.lib")
    file(WRITE "${_COMBINED_DEF}" "${_DEF_NODE_API}\n${_DEF_JS_EXPORTS}\n")

    find_program(MSVC_LIB_EXE lib REQUIRED)
    add_custom_command(
      OUTPUT "${_NODE_API_LIB}"
      COMMAND "${MSVC_LIB_EXE}" /nologo "/def:${_COMBINED_DEF}" "/out:${_NODE_API_LIB}" /machine:x64
      DEPENDS "${_COMBINED_DEF}"
      COMMENT "Generating delay-loaded Node-API import library"
    )
    add_custom_target(cnori_node_api_implib DEPENDS "${_NODE_API_LIB}")
  endif()

  add_library(cnori_native SHARED ${CNORI_NAPI_SOURCES})
  target_link_libraries(cnori_native PRIVATE cnori_core)
  target_include_directories(cnori_native PRIVATE
    "${NODE_API_HEADERS_DIR}/include"
    "${NODE_ADDON_API_DIR}"
  )
  target_compile_definitions(cnori_native PRIVATE
    NAPI_VERSION=9
    NODE_ADDON_API_CPP_EXCEPTIONS
    CNORI_VERSION="${PROJECT_VERSION}"  # shown in Help > About; a test compares it with package.json
  )

  set_target_properties(cnori_native PROPERTIES
    PREFIX ""
    SUFFIX ".node"
    OUTPUT_NAME "cnori_native"
  )

  if(MSVC)
    add_dependencies(cnori_native cnori_node_api_implib)
    target_compile_options(cnori_native PRIVATE /W4 /WX /permissive- /EHsc)
    target_compile_definitions(cnori_native PRIVATE _CRT_SECURE_NO_WARNINGS NOMINMAX WIN32_LEAN_AND_MEAN CNORI_CRT_STATIC=1)
    target_link_libraries(cnori_native PRIVATE "${_NODE_API_LIB}" delayimp.lib)
    target_link_options(cnori_native PRIVATE "/DELAYLOAD:NODE.EXE")
  elseif(APPLE)
    target_compile_options(cnori_native PRIVATE -Wall -Wextra -Wpedantic -Werror)
    target_link_options(cnori_native PRIVATE -undefined dynamic_lookup)
  else()
    target_compile_options(cnori_native PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()
else()
  message(WARNING "node-api-headers or node-addon-api not found; skipping cnori_native target")
endif()

# ------------------------------------------------------------------------------
# Catch2 Unit & SIMD Parity Tests
# ------------------------------------------------------------------------------
option(CNORI_BUILD_TESTS "Build Catch2 unit and SIMD parity tests" ON)
option(CNORI_BUILD_BENCHMARKS "Build C++ micro-benchmarks" ON)

if(CNORI_BUILD_TESTS)
  FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG        v3.8.0
    GIT_SHALLOW    TRUE
  )
  FetchContent_MakeAvailable(Catch2)

  enable_testing()
  add_executable(cnori_tests
    tests/test_cpuid.cpp
    tests/test_simd_probe.cpp
    tests/test_phase1.cpp
    tests/test_phase2.cpp
    tests/test_phase3.cpp
    tests/test_phase4.cpp
    tests/test_phase5.cpp
    tests/test_phase6.cpp
    tests/test_phase7.cpp
    tests/test_versioning.cpp
    tests/test_progress_cancel.cpp
    tests/test_file_io.cpp
    tests/test_registry_stress.cpp
    tests/test_uncapped_neighbourhoods.cpp
    tests/test_kdtree_h14.cpp
    tests/test_parser_fuzz.cpp
    tests/test_gltf_h13.cpp
    tests/test_thread_pool_h26.cpp
    tests/test_octree_h08.cpp
    tests/test_cache_budget_h09.cpp
    tests/test_gpu_tile_h22.cpp
    tests/test_las_h12.cpp
    tests/test_sensor_pose_h11.cpp
    tests/test_delaunay_h15.cpp
    tests/test_e57_h11b.cpp
    tests/test_morton_h24.cpp
    tests/test_cnori_v2_h27.cpp
    tests/test_history_h28.cpp
    tests/test_ply_h31.cpp
    tests/test_raster_h32.cpp
    tests/test_polylines_h34.cpp
    tests/test_ransac_poisson_h33.cpp
    tests/test_cnori_mapped_h27c.cpp
    tests/test_batch_reader_h27b1.cpp
    tests/test_cnori_ingest_h27b2.cpp
    tests/test_cnori_ingest_h27b3.cpp
    tests/test_ingest_disk_bl092.cpp
    tests/test_mapped_release_bl091.cpp
    tests/test_mapped_streambuf_bl095.cpp
    tests/test_laz_batch_bl067.cpp
    tests/test_ingest_header_bounds_bl068.cpp
    tests/test_glb_bl031.cpp
    tests/test_las_rgb_11_0.cpp
    tests/test_subsample_11_0.cpp
  tests/test_octree_lod_bl102.cpp
  tests/test_octree_scalar_field_11_0.cpp
  tests/test_review_11_0_u.cpp
    tests/test_gltf_bl055.cpp
    tests/test_laz_direct_bl077.cpp
    tests/test_las_e57_scalars.cpp
    tests/test_e57_bl056.cpp
    tests/test_operator_outputs_bl112.cpp
    tests/test_shown_position_bl086.cpp
    tests/test_scalar_fields_bl118.cpp
  )
  target_link_libraries(cnori_tests PRIVATE cnori_core Catch2::Catch2WithMain)
  target_compile_definitions(cnori_tests PRIVATE CNORI_REPO_ROOT_STR="${CNORI_REPO_ROOT_CMAKE}")
  # H-12: third-party LAS/LAZ samples (PDAL, LAStools, TerraScan) shipped with lazperf's sources.
  target_compile_definitions(cnori_tests PRIVATE CNORI_LAZPERF_TESTDATA="${lazperf_SOURCE_DIR}/cpp/test/raw-sets")
  if(MSVC)
    target_compile_options(cnori_tests PRIVATE /W4 /WX /permissive- /EHsc)
  else()
    target_compile_options(cnori_tests PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()

  include(CTest)
  list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
  include(Catch)
  catch_discover_tests(cnori_tests)
endif()

# ------------------------------------------------------------------------------
# Micro-Benchmarks
# ------------------------------------------------------------------------------
if(CNORI_BUILD_BENCHMARKS)
  add_executable(cnori_bench
    benchmarks/bench_main.cpp
  )
  target_link_libraries(cnori_bench PRIVATE cnori_core)
  target_compile_definitions(cnori_bench PRIVATE CNORI_REPO_ROOT_STR="${CNORI_REPO_ROOT_CMAKE}")
  if(MSVC)
    target_compile_options(cnori_bench PRIVATE /W4 /WX /permissive- /EHsc)
  else()
    target_compile_options(cnori_bench PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endif()
endif()
