[简体中文](./googlenet.md) | English

# Benchmark — GoogLeNet image classification

| item | value |
|---|---|
| task | image classification, `googlenet_224_static_b1` |
| chip | NX-7100-D032-L, aarch64 |
| precision | FP16 (BSTNNX `f16`) |
| input | FP16 NCHW `[1,3,224,224]`, batch 1 |
| metric | FPS, on-board benchmark throughput, excluding application image preprocessing and visualization |
| tool | `bsnn-sampbench` |
| iterations | 100, 4 parallel, warmup 1, compare disabled |
| runtime | libbsnnrt v1.5.7 |

## Results

| model | FPS |
|---|---:|
| `googlenet_224_static_b1` | 2640.05 |

## Reproduce

Copy the repository files to the board and run from the repository root. The board needs BSNN runtime, `bsnn-sampbench`, Bash, `tar` and `sha256sum`. If the tool is not in `PATH`, set the `BENCH` environment variable to the actual tool path on the board before running the commands.

```bash
(
  set -euo pipefail
  BENCH="${BENCH:-bsnn-sampbench}"

  # Verify the complete model package and extract it into a new board test directory
  printf '%s  %s\n' \
    '396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341' \
    'model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz' | sha256sum -c -
  TEST_DIR="./benchmark_run_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir "$TEST_DIR"
  tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C "$TEST_DIR"

  # On-board pure-inference performance test: 100 loops, 4 parallel frames
  set +e
  "$BENCH" -m "$TEST_DIR/googlenet_224_static_b1/metadata.bin" \
    -l 100 -p 4 2>&1 | tee "$TEST_DIR/benchmark.log"
  status=("${PIPESTATUS[@]}")
  printf 'benchmark_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > "$TEST_DIR/exit_status.txt"
  (( status[0] == 0 && status[1] == 0 ))
)
```

Single-image classification functional check, producing Top-5 results and a visualization:

```bash
(
  set -euo pipefail
  # Extract the complete model package into a new application run directory
  printf '%s  %s\n' \
    '396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341' \
    'model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz' | sha256sum -c -
  APP_DIR="./classification_run_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir "$APP_DIR"
  tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C "$APP_DIR"

  set +e
  ./runtime/cpp/googlenet_app \
    --model "$APP_DIR/googlenet_224_static_b1/metadata.bin" \
    --image ./test_data/input_original.jpg \
    --labels ./test_data/imagenet_labels.txt \
    --output "$APP_DIR/output" --topk 5 \
    2>&1 | tee "$APP_DIR/app.log"
  status=("${PIPESTATUS[@]}")
  printf 'app_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > "$APP_DIR/exit_status.txt"
  (( status[0] == 0 && status[1] == 0 ))
)
```

For environment details, see [runtime_envs.md](../../runtime_envs.md); for the model package, see [googlenet_224_static_b1.tgz](../../model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz).
