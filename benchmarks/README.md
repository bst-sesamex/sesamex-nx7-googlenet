简体中文 | [English](./README_en.md)

# benchmarks — 板端 FPS 实测

> GoogLeNet 图像分类模型在 NX-7100-D032-L 上的板端 FPS 实测。

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `googlenet_224_static_b1` | **2640.05** |

测试使用 `bsnn-sampbench`，loop 100、parallel frame 4、warmup 1、compare 关闭。板端 runtime 为 `libbsnnrt v1.5.7`；环境信息见 [runtime_envs.md](../runtime_envs.md)。

## 复现

将代码仓库文件复制到板端，从代码仓库根目录执行。板端需要 `bsnn-sampbench`、BSNN runtime 和 `tar`。如果 benchmark 工具不在 `PATH` 中，执行前将环境变量 `BENCH` 设置为板端该工具的实际路径。

```bash
(
  set -euo pipefail
  BENCH="${BENCH:-bsnn-sampbench}"

  # 校验完整模型包并解压到新的板端测试目录
  printf '%s  %s\n' \
    '396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341' \
    'model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz' | sha256sum -c -
  TEST_DIR="./benchmark_run_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir "$TEST_DIR"
  tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C "$TEST_DIR"

  # 板端纯推理性能测试：100 次，4 并行
  set +e
  "$BENCH" -m "$TEST_DIR/googlenet_224_static_b1/metadata.bin" \
    -l 100 -p 4 2>&1 | tee "$TEST_DIR/benchmark.log"
  status=("${PIPESTATUS[@]}")
  printf 'benchmark_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > "$TEST_DIR/exit_status.txt"
  (( status[0] == 0 && status[1] == 0 ))
)
```

> batch 1，结果为板端 benchmark 的纯推理吞吐，不包含 App 图像预处理和可视化时间。
