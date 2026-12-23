简体中文 | [English](./README_en.md)

# evaluator — 精度验证

> 使用同一输入，比较 GoogLeNet 原始权重 FP32 CPU 输出与 NX-7100-D032-L 板端 FP16 输出，指标为余弦相似度和 MAE。

## 验证标准

本次比较使用一份编译 reference 输入 tensor，shape 为 `[1,3,224,224]`、NCHW、FP16 小端格式。CPU 将该输入逐值转换为 FP32 后，使用原始权重执行推理；板端使用同一输入执行 FP16 推理。比较输出为 `logits`，shape 为 `[1,1000]`。

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

比较前将两端输出转换为 FP64；零范数的余弦相似度记为 `null`。本次报告测量数值，不设置通用通过阈值。

## 实测结果

| 模型 | 余弦相似度 | MAE |
|---|---:|---:|
| `googlenet_224_static_b1` | 0.9999981144107168 | 0.001646183494478464 |

> 测试条件：NX-7100-D032-L，单份编译 reference 输入，原始模型 FP32 CPU 对比板端 FP16 输出。该结果不代表 ImageNet 数据集准确率。

## 使用方法

以下文件均位于代码仓库中：

- 验证脚本：[eval_validate.py](./eval_validate.py)；
- 原始权重：[googlenet-1378be20.pth](../conversion/assets/pt/googlenet-1378be20.pth)；
- 编译 reference 输入：[googlenet_reference_input_fp16.bin](../test_data/googlenet_reference_input_fp16.bin)；
- 已保存的 FP32 CPU 输出：[googlenet_cpu_logits_fp32.bin](../test_data/googlenet_cpu_logits_fp32.bin)；
- 已保存的 FP16 板端输出：[googlenet_board_logits_fp16.bin](../test_data/googlenet_board_logits_fp16.bin)。

从代码仓库根目录执行。复算已保存输出需要 Python 3 和 NumPy；重新执行 CPU 推理还需要 PyTorch 和 torchvision。本次使用 PyTorch 2.6.0、torchvision 0.21.0 和 NumPy 1.26.4。

```bash
(
  set -euo pipefail
  # 创建新的验证目录，保留此前的验证结果
  RESULT_DIR="./evaluator_run_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir "$RESULT_DIR"

  # 1. 使用归档的 CPU 和板端输出复算原始比较指标
  python3 evaluator/eval_validate.py \
    --cpu test_data/googlenet_cpu_logits_fp32.bin \
    --board test_data/googlenet_board_logits_fp16.bin \
    --output "$RESULT_DIR/archived_metrics.json"

  # 2. 用原始权重和同一 reference 输入重新执行 CPU FP32 推理
  python3 evaluator/eval_validate.py \
    --weights conversion/assets/pt/googlenet-1378be20.pth \
    --input test_data/googlenet_reference_input_fp16.bin \
    --board test_data/googlenet_board_logits_fp16.bin \
    --save-cpu "$RESULT_DIR/cpu_logits_fp32.bin" \
    --output "$RESULT_DIR/recomputed_metrics.json"
)
```

归档的 CPU 输出来自原始项目源码和权重的 FP32 推理；重新推理入口使用安装环境的 torchvision GoogLeNet 实现，严格加载同一权重。两种方式均与同一份归档板端输出比较。脚本核验 tensor 大小和有限值；输入来源及文件身份由归档记录和 SHA-256 确认。
