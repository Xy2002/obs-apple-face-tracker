cmake_minimum_required(VERSION 3.22)
project(obs-apple-face-tracker VERSION 1.0.0 LANGUAGES C CXX OBJC OBJCXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OBJCXX_STANDARD 20)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_ARCHITECTURES "arm64")

if(NOT APPLE)
    message(FATAL_ERROR "obs-apple-face-tracker supports Apple Silicon macOS only.")
endif()

option(AFT_PORTABLE_ARM64 "Build portable Apple Silicon binary (-mcpu=apple-m1) for distribution" OFF)
set(OBS_APP_FRAMEWORKS "/Applications/OBS.app/Contents/Frameworks" CACHE PATH "Path to OBS.app Contents/Frameworks")

# Native Apple Silicon optimization flags.
if(AFT_PORTABLE_ARM64)
    set(AFT_CPU_FLAG "-mcpu=apple-m1")
else()
    set(AFT_CPU_FLAG "-mcpu=native")
endif()
set(AFT_OPT_FLAGS -O3 ${AFT_CPU_FLAG} -Wall -Wextra -Wno-unused-parameter)

set(OBS_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/obs-studio/libobs")
set(OBS_CONFIG_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/obs-config")

# Core pure C++20 library (unit-testable, zero OBS dependency)
add_library(aft_core STATIC
    src/speaker_selector.cpp
    src/camera_controller.cpp
)
target_include_directories(aft_core PUBLIC src)
target_compile_options(aft_core PRIVATE ${AFT_OPT_FLAGS})

# Core Apple Silicon Metal + IOSurface + Vision ANE engine (zero OBS dependency)
add_library(aft_apple STATIC
    src/metal_iosurface_pool.mm
    src/vision_engine.mm
)
target_include_directories(aft_apple PUBLIC src)
target_compile_options(aft_apple PRIVATE ${AFT_OPT_FLAGS} -fobjc-arc)
target_link_libraries(aft_apple PUBLIC
    aft_core
    "-framework CoreML"
    "-framework Foundation"
    "-framework Metal"
    "-framework Vision"
    "-framework CoreVideo"
    "-framework IOSurface"
    "-framework Accelerate"
)

# OBS Studio 33.x plugin bundle (.plugin)
if(EXISTS "${OBS_INCLUDE_DIR}/obs-module.h" AND EXISTS "${OBS_APP_FRAMEWORKS}/libobs.framework")
    add_library(obs-apple-face-tracker MODULE
        src/plugin_main.mm
        src/face_tracker_filter.mm
        data/effects/face_tracker_crop.effect
    )
    target_include_directories(obs-apple-face-tracker PRIVATE
        src
        "${OBS_INCLUDE_DIR}"
        "${OBS_CONFIG_DIR}"
    )
    target_compile_options(obs-apple-face-tracker PRIVATE
        ${AFT_OPT_FLAGS}
        -fobjc-arc
        -fvisibility=hidden
    )
    target_compile_definitions(obs-apple-face-tracker PRIVATE
        HAVE_OBSCONFIG_H
    )

    set_source_files_properties(data/effects/face_tracker_crop.effect PROPERTIES
        MACOSX_PACKAGE_LOCATION "Resources/effects"
    )

    target_link_options(obs-apple-face-tracker PRIVATE
        "-F${OBS_APP_FRAMEWORKS}"
        "-Wl,-rpath,@executable_path/../Frameworks"
    )
    target_link_libraries(obs-apple-face-tracker PRIVATE
        aft_apple
        "-framework libobs"
        "-framework CoreML"
        "-framework Foundation"
        "-framework Metal"
        "-framework Vision"
        "-framework CoreVideo"
        "-framework IOSurface"
        "-framework Accelerate"
    )

    set_target_properties(obs-apple-face-tracker PROPERTIES
        BUNDLE TRUE
        BUNDLE_EXTENSION "plugin"
        PREFIX ""
        MACOSX_BUNDLE_INFO_PLIST "${CMAKE_CURRENT_SOURCE_DIR}/cmake/Info.plist.in"
        MACOSX_BUNDLE_BUNDLE_NAME "obs-apple-face-tracker"
        MACOSX_BUNDLE_GUI_IDENTIFIER "io.github.xy2002.obs-apple-face-tracker"
        MACOSX_BUNDLE_SHORT_VERSION_STRING "${PROJECT_VERSION}"
        MACOSX_BUNDLE_BUNDLE_VERSION "${PROJECT_VERSION}"
        XCODE_ATTRIBUTE_LD_RUNPATH_SEARCH_PATHS "@executable_path/../Frameworks"
    )
else()
    message(STATUS "Skipping obs-apple-face-tracker plugin target (run ./scripts/fetch_obs_headers.sh and ensure OBS.app is installed at ${OBS_APP_FRAMEWORKS}).")
endif()

# Unit tests
enable_testing()
add_executable(unit_tests tests/unit_tests.cpp)
target_link_libraries(unit_tests PRIVATE aft_core)
target_compile_options(unit_tests PRIVATE ${AFT_OPT_FLAGS})
add_test(NAME unit_tests COMMAND unit_tests)

# Standalone Apple Silicon M4 Metal -> IOSurface -> ANE microbenchmark
add_executable(metal_ane_benchmark tests/metal_ane_benchmark.mm)
target_link_libraries(metal_ane_benchmark PRIVATE
    aft_apple
    "-framework CoreGraphics"
    "-framework ImageIO"
)
target_compile_options(metal_ane_benchmark PRIVATE ${AFT_OPT_FLAGS} -fobjc-arc)

# Optional head-to-head benchmark vs obs-face-tracker (dlib HOG / correlation_tracker / MMOD CNN).
# NOTE: dlib is NEVER linked into obs-apple-face-tracker.plugin.
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/dlib/dlib/CMakeLists.txt")
    set(DLIB_NO_GUI_SUPPORT ON CACHE BOOL "" FORCE)
    set(DLIB_PNG_SUPPORT OFF CACHE BOOL "" FORCE)
    set(DLIB_JPEG_SUPPORT OFF CACHE BOOL "" FORCE)
    set(DLIB_GIF_SUPPORT OFF CACHE BOOL "" FORCE)
    set(DLIB_WEBP_SUPPORT OFF CACHE BOOL "" FORCE)
    set(DLIB_JXL_SUPPORT OFF CACHE BOOL "" FORCE)
    set(DLIB_USE_FFMPEG OFF CACHE BOOL "" FORCE)
    set(DLIB_LINK_WITH_SQLITE3 OFF CACHE BOOL "" FORCE)
    set(DLIB_USE_CUDA OFF CACHE BOOL "" FORCE)
    set(DLIB_USE_BLAS ON CACHE BOOL "" FORCE)
    set(DLIB_USE_LAPACK ON CACHE BOOL "" FORCE)
    set(DLIB_ENABLE_ASSERTS OFF CACHE BOOL "" FORCE)

    if(EXISTS "/opt/homebrew/opt/openblas/lib/libopenblas.dylib")
        set(CMAKE_PREFIX_PATH "/opt/homebrew/opt/openblas;${CMAKE_PREFIX_PATH}")
        set(BLAS_LIBRARIES "/opt/homebrew/opt/openblas/lib/libopenblas.dylib" CACHE FILEPATH "" FORCE)
        set(LAPACK_LIBRARIES "/opt/homebrew/opt/openblas/lib/libopenblas.dylib" CACHE FILEPATH "" FORCE)
    endif()

    add_subdirectory(third_party/dlib dlib_build EXCLUDE_FROM_ALL)

    add_executable(compare_benchmark tests/compare_benchmark.mm)
    target_link_libraries(compare_benchmark PRIVATE
        aft_apple
        dlib::dlib
        "-framework CoreGraphics"
        "-framework ImageIO"
        "-framework Accelerate"
    )
    target_compile_options(compare_benchmark PRIVATE ${AFT_OPT_FLAGS} -fobjc-arc)
endif()
