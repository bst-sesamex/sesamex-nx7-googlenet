#!/usr/bin/env bash
# Run inside a prepared target SDK environment; no Docker installation is assumed.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${SDKTARGETSYSROOT:?Initialize the target SDK environment first}"
: "${CC:?Initialize the target SDK compiler first}"
: "${CXX:?Initialize the target SDK compiler first}"
OPENCV_INCLUDE_DIR="${OPENCV_INCLUDE_DIR:-include}"
BUILD_DIR="${BUILD_DIR:-build}"
case "$BUILD_DIR" in /*) BUILD_PATH="$BUILD_DIR" ;; *) BUILD_PATH="$HERE/$BUILD_DIR" ;; esac
case "$OPENCV_INCLUDE_DIR" in /*) ;; *) OPENCV_INCLUDE_DIR="$HERE/$OPENCV_INCLUDE_DIR" ;; esac
[[ -f "$OPENCV_INCLUDE_DIR/opencv2/core.hpp" ]] || { printf 'OpenCV headers not found\n' >&2; exit 1; }
[[ ! -e "$BUILD_PATH" && ! -L "$BUILD_PATH" ]] || { printf 'Build directory already exists; choose a new BUILD_DIR\n' >&2; exit 1; }
mkdir "$BUILD_PATH"
cmake_args=(-S "$HERE" -B "$BUILD_PATH" -DCMAKE_BUILD_TYPE=Release "-DOPENCV_INCLUDE_DIR=$OPENCV_INCLUDE_DIR")
if [[ -n "${CMAKE_TOOLCHAIN_FILE:-}" ]]; then
  cmake_args+=("-DCMAKE_TOOLCHAIN_FILE=$CMAKE_TOOLCHAIN_FILE")
fi
cmake "${cmake_args[@]}"
cmake --build "$BUILD_PATH" --parallel
ELF="$BUILD_PATH/googlenet_app"
[[ -f "$ELF" ]] || { printf 'Build output missing\n' >&2; exit 1; }
file "$ELF"
readelf -h "$ELF" | grep -E 'Class:|Machine:|Type:'
readelf -d "$ELF" | grep NEEDED
sha256sum "$ELF"
printf 'Build output: %s\n' "$ELF"
