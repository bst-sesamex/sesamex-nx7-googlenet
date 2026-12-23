# A2000 SDK cross-build configuration for the GoogLeNet application.
# OpenCV headers default to the repository include/ directory. The caller can
# override them; target library paths are derived from SDKTARGETSYSROOT.
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT DEFINED ENV{SDKTARGETSYSROOT} OR "$ENV{SDKTARGETSYSROOT}" STREQUAL "")
    message(FATAL_ERROR "Initialize the target SDK environment first")
endif()
set(SDK_SYSROOT "$ENV{SDKTARGETSYSROOT}")
set(OPENCV_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include" CACHE PATH "Target-compatible OpenCV include directory")
if(NOT EXISTS "${OPENCV_INCLUDE_DIR}/opencv2/core.hpp")
    message(FATAL_ERROR "Set OPENCV_INCLUDE_DIR to a directory containing opencv2/core.hpp")
endif()
set(OPENCV_LIB_DIR "${SDK_SYSROOT}/usr/lib/aarch64-linux-gnu" CACHE PATH "Target OpenCV library directory")
foreach(lib opencv_core.so.406 opencv_imgproc.so.406 opencv_imgcodecs.so.406)
    if(NOT EXISTS "${OPENCV_LIB_DIR}/lib${lib}")
        message(FATAL_ERROR "Missing target library: lib${lib}")
    endif()
endforeach()
set(BLAS_LIB "${OPENCV_LIB_DIR}/blas/libblas.so.3")
set(LAPACK_LIB "${OPENCV_LIB_DIR}/lapack/liblapack.so.3")
if(NOT EXISTS "${BLAS_LIB}" OR NOT EXISTS "${LAPACK_LIB}")
    message(FATAL_ERROR "Missing target BLAS or LAPACK library")
endif()

add_executable(googlenet_app src/main.cpp)
target_include_directories(googlenet_app PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${OPENCV_INCLUDE_DIR}"
)
target_link_options(googlenet_app PRIVATE
    "-Wl,-rpath-link,${OPENCV_LIB_DIR}"
    "-Wl,-rpath-link,${OPENCV_LIB_DIR}/blas"
    "-Wl,-rpath-link,${OPENCV_LIB_DIR}/lapack"
)
target_link_libraries(googlenet_app PRIVATE
    "${OPENCV_LIB_DIR}/libopencv_imgcodecs.so.406"
    "${OPENCV_LIB_DIR}/libopencv_imgproc.so.406"
    "${OPENCV_LIB_DIR}/libopencv_core.so.406"
    "${LAPACK_LIB}"
    "${BLAS_LIB}"
    bsnnrt
)
target_compile_options(googlenet_app PRIVATE -O2 -Wall -Wextra -Wpedantic)
