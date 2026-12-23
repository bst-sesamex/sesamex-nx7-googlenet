[English](./googlenet_en.md) | 简体中文

# Benchmark — GoogLeNet 图像分类

| 项目 | 值 |
|---|---|
| 任务 | 图像分类，`googlenet_224_static_b1` |
| 芯片 | NX-7100-D032-L，aarch64 |
| 精度 | FP16（BSTNNX `f16`） |
| 输入 | FP16 NCHW `[1,3,224,224]`，batch 1 |
| 指标 | FPS，板端 benchmark 吞吐，不含应用图像预处理和可视化 |
| 工具 | `bsnn-sampbench` |
| 迭代 | 100，4 并行，warmup 1，compare 关闭 |
| runtime | libbsnnrt v1.5.7 |

## 实测 FPS

| 模型 | FPS |
|---|---:|
| `googlenet_224_static_b1` | 2640.05 |

## 复现

将仓库文件复制到板端，从代码仓库根目录执行。板端需提供 BSNN runtime、`bsnn-sampbench`、Bash、`tar` 和 `sha256sum`；工具不在 `PATH` 中时，将环境变量 `BENCH` 设置为板端实际工具路径。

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

单张图像分类功能验证，生成 Top-5 结果和可视化图：

```bash
(
  set -euo pipefail
  # 将完整模型包解压到新的应用运行目录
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

环境说明见 [runtime_envs.md](../../runtime_envs.md)；模型包见 [googlenet_224_static_b1.tgz](../../model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz)。
