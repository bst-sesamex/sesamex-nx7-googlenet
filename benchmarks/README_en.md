[简体中文](./README.md) | English

# benchmarks — On-board FPS results

> Measured on-board FPS for the GoogLeNet image-classification model on NX-7100-D032-L.

## Results

| model | FPS |
|---|---:|
| `googlenet_224_static_b1` | **2640.05** |

The test used `bsnn-sampbench` with loop 100, parallel frame 4, warmup 1 and comparison disabled. The board runtime was `libbsnnrt v1.5.7`; see [runtime_envs.md](../runtime_envs.md) for environment information.

## Reproduce

Copy the code repository files to the board and run from the repository root. The board needs `bsnn-sampbench`, BSNN runtime and `tar`. If the benchmark tool is not in `PATH`, set the `BENCH` environment variable to the tool's actual path on the board before running the commands.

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

> Batch 1. The result is pure-inference throughput from the on-board benchmark; it excludes application image preprocessing and visualization time.
