[English](./README_en.md) | 简体中文

# conversion — 模型编译

> 流程：PyTorch 权重导出 ONNX，再使用 NX-7100-D032-L 工具链编译为 BSTNNX FP16 模型包。

```
.pth --export_onnx.py--> .onnx --bst_run -ss--> <权重名>_compile/<RUN_ID>/result/
```

| 文件 | 说明 |
|---|---|
| `export_onnx.py` | 导出 GoogLeNet，opset 17，输入 `[1,3,224,224]`，输出 logits |
| `assets/pt/`、`assets/onnx/` | 原始权重与导出的 ONNX |
| `assets/MANIFEST.txt` | 原始权重和 ONNX 的大小与 SHA-256 清单 |
| `export_onnx.sh` | 使用默认参数导出 ONNX 并比较 PyTorch 与 ONNX Runtime 输出 |

## 使用方法

以下命令从代码仓库的 `conversion/` 目录执行。导出环境使用 Python 3.10.22、PyTorch 2.6.0、torchvision 0.21.0、NumPy 1.26.4、ONNX 1.16.2 和 ONNX Runtime 1.18.1。模型编译使用 NX-7100-D032-L `bst_run` 工具链；导出和编译分别在对应工具环境中执行。

```bash
# 1. 计算权重与 ONNX 的摘要，并与 assets/MANIFEST.txt 对照
sha256sum assets/pt/googlenet-1378be20.pth assets/onnx/googlenet_224_static_b1.onnx

# 2. 在导出环境中复现 ONNX 导出；结果写入新的 ignore/ 文件
mkdir -p ignore
EXPORT_ID="reexport_$(date -u +%Y%m%dT%H%M%SZ)"
python3 export_onnx.py --weights assets/pt/googlenet-1378be20.pth \
  --output "ignore/${EXPORT_ID}.onnx" \
  --report "ignore/${EXPORT_ID}_validation.json" \
  --batch-size 1 --height 224 --width 224 --opset 17 --seed 0

# 3. 在 NX-7100-D032-L bst_run 环境中编译，输出到新的权重编译运行目录
(
  set -e
  COMPILE_ROOT=../../googlenet-1378be20_compile
  RUN_ID="reproduce_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "$COMPILE_ROOT"
  mkdir "$COMPILE_ROOT/$RUN_ID"
  mkdir "$COMPILE_ROOT/$RUN_ID/logs"
  RUN_DIR="$(cd "$COMPILE_ROOT/$RUN_ID" && pwd -P)"
  MODEL="$(pwd -P)/assets/onnx/googlenet_224_static_b1.onnx"
  set -o pipefail
  set +e
  bst_run -m="$MODEL" -r="$RUN_DIR/result" -it=f16 -t=A2000L -ss --no-color \
    2>&1 | tee "$RUN_DIR/logs/compile.log"
  status=("${PIPESTATUS[@]}")
  printf 'bst_run_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > "$RUN_DIR/logs/exit_status.txt"
  (( status[0] == 0 && status[1] == 0 ))
)

# 4. 核对仓库内已归档模型包的摘要
sha256sum ../model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz
```

导出和编译命令使用新文件或新运行目录，不覆盖已有资产。第 2 步生成新的 ONNX；第 3 步编译的是仓库中已归档的 ONNX，而不是第 2 步的新文件。第 4 步核对的是仓库中已归档的模型包，并非第 3 步的新产物，其 SHA-256 为 `396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341`。

第 3 步子 shell 内的编译命令（`MODEL` 和 `RUN_DIR` 仅在该子 shell 内定义）：

```bash
bst_run -m="$MODEL" -r="$RUN_DIR/result" -it=f16 -t=A2000L -ss --no-color
```

- `-it=f16`：FP16 编译；`-t=A2000L`：指定目标芯片。
- `-ss`：跳过 simulator；本次未使用 `-sr`，编译器生成了 reference 输入和输出。
- 本次 `compile`、`dagdump`、`happy` 和 `op_pack` 为 PASS；`sim`、编译期 `compare` 和编译期 `onboard` 为 SKIP。模型包保存在 [model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz](../model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz)。

## 说明

- 导出时严格加载原始权重，移除辅助头并设置 `eval()`；模型内部 `transform_input=True`。
- 固定随机 FP32 输入下，PyTorch 与 ONNX Runtime 输出的 cosine 为 `0.9999999999994259`，MAE 为 `1.0532625019550324e-06`。
- 板端 `bsnn-sampbench` 性能测试记录 FPS `2640.05`；板端工具报告 bit-exact match。该结果分别来自性能模式和 reference 比较模式，不等同于 simulator 比较结果。
