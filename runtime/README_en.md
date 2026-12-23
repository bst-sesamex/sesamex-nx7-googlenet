[简体中文](./README.md) | English

# runtime — On-board demos

> Target chip: **NX-7100-D032-L**. The C++ and Python classification applications use the same GoogLeNet FP16 model package.

| directory | description |
|---|---|
| `cpp/` | C++ single-image classification application linked with BSNN runtime and OpenCV |
| `python/` | Python single-image classification application calling BSNN runtime via ctypes |

## C++ demo

For cross-compilation, first initialize the toolchain in the NX-7100-D032-L SDK environment so that `SDKTARGETSYSROOT`, `CC` and `CXX` are available, and prepare CMake and the BSNN and OpenCV 4.6 target libraries. Run from the repository root:

```bash
bash runtime/cpp/build.sh
```

By default, the script uses the OpenCV headers in `runtime/cpp/include/` and creates `googlenet_app` in a new `runtime/cpp/build/` directory. If that build directory already exists, the script exits without overwriting it. The current CMake configuration looks under the SDK sysroot's `usr/lib/aarch64-linux-gnu/` for the OpenCV `core`, `imgproc` and `imgcodecs` `.so.406` libraries, plus `blas/libblas.so.3` and `lapack/liblapack.so.3`; the target SDK must provide these paths and libraries. The repository source has been cross-compiled successfully, but the newly built executable has a different hash from the existing file used below and has not been tested on the board.

Prepare BSNN runtime and OpenCV 4.6 runtime libraries on the board, then run from the repository root:

```bash
(
  set -euo pipefail
  # Verify and extract the complete model package into a new run directory
  printf '%s  %s\n' \
    '396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341' \
    'model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz' | sha256sum -c -
  mkdir ./runtime_c_run
  tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C ./runtime_c_run

  # Run Top-5 classification on one image and save the log
  set +e
  ./runtime/cpp/googlenet_app \
    --model ./runtime_c_run/googlenet_224_static_b1/metadata.bin \
    --image ./test_data/input_original.jpg \
    --labels ./test_data/imagenet_labels.txt \
    --output ./runtime_c_run/output --topk 5 \
    2>&1 | tee ./runtime_c_run/run.log
  status=("${PIPESTATUS[@]}")
  printf 'app_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > ./runtime_c_run/exit_status.txt
  (( status[0] == 0 && status[1] == 0 ))
)
```

`runtime_c_run/` must be a new directory that does not already exist. Application results are written under its `output/` subdirectory, including `top5.json`, `result_panel.jpg`, input and output tensors, and `timing.json`.

## Python demo

Prepare Python 3, NumPy, OpenCV and BSNN runtime on the board, then run from the repository root:

```bash
(
  set -euo pipefail
  # Verify and extract the complete model package into a new run directory
  printf '%s  %s\n' \
    '396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341' \
    'model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz' | sha256sum -c -
  mkdir ./runtime_python_run
  tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C ./runtime_python_run

  # Run Top-5 classification on one image and save the log
  set +e
  python3 ./runtime/python/googlenet_app.py \
    --model ./runtime_python_run/googlenet_224_static_b1/metadata.bin \
    --image ./test_data/input_original.jpg \
    --labels ./test_data/imagenet_labels.txt \
    --output ./runtime_python_run/output --topk 5 \
    2>&1 | tee ./runtime_python_run/run.log
  status=("${PIPESTATUS[@]}")
  printf 'app_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > ./runtime_python_run/exit_status.txt
  (( status[0] == 0 && status[1] == 0 ))
)
```

`runtime_python_run/` must be a new directory that does not already exist. Application results are written under its `output/` subdirectory. The example image [test_data/input_original.jpg](../test_data/input_original.jpg) is a re-encoded image saved by a previous board application run.
