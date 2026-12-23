[English](./README_en.md) | 简体中文

# sesamex-nx7-googlenet

GoogLeNet（Inception v1）在 BST **NX-7100-D032-L** 上的图像分类部署工程，包含一个 BSTNNX FP16 模型包，以及 C/C++ 和 Python 单张图像分类入口。

- **用途**：ImageNet-1K 单张图像分类，输出 Top-5 类别和概率。
- **上游**：torchvision GoogLeNet；原始权重为 `googlenet-1378be20.pth`。
- **工具链**：模型编译使用 `bst_ai_tools_2.2.0-a2000l` 容器（镜像 `bst_ai_tools:2.2.0-a2000l`，BSTNNX `0.0.17-prod`）；C/C++ 应用交叉编译使用 `hanhai-sdk-manager-25-a2000l` 容器、NX-7100-D032-L SDK 和 AArch64 GNU C++ 编译器 `13.3.0`。
- **板端 runtime**：`libbsnnrt v1.5.7`，NX-7100-D032-L aarch64。

## 1. 模型与参数

| 参数 | 值 |
|---|---|
| 输入 | `[1,3,224,224]`，FP16，NCHW；输入图像经中心正方形裁剪、resize、BGR→RGB 和归一化 |
| 输出 | `logits`，`[1,1000]`，FP16，NCHW compact |
| 后处理 | CPU：FP16 logits 转 FP32 → softmax → Top-5 |
| 类别数 | 1000（ImageNet-1K） |
| 精度 | FP16 |
| batch | 1 |

外部图像预处理为 `(pixel/255 - 0.5) / 0.5`；模型内部保留 `transform_input=True`。

## 2. 支持的模型与板端 FPS

> 测试条件：NX-7100-D032-L，`bsnn-sampbench`，batch 1，loop 100，parallel frame 4，compare 关闭。

| 模型 | FPS |
|---|---:|
| `googlenet_224_static_b1` | **2640.05** |

板端 benchmark 的纯推理吞吐不包含 App 图像预处理和可视化时间。

## 3. 目录结构

```text
├── README.md / README_cn.md / README_en.md   中文 / 中文 / English
├── use.md                                    目录用途说明
├── runtime_envs.md                           板端和工具链环境
├── LICENSE                                   许可说明
├── manifest.yaml                             模型和资产摘要
├── conversion/                               权重导出、ONNX 和编译说明
├── model/a2000l/                             NX-7100-D032-L 模型 tgz 包
├── runtime/cpp/                              C/C++ 板端 App
├── runtime/python/                           Python 板端 App
├── evaluator/                                FP32 CPU 与板端输出数值比较
├── benchmarks/                               板端 benchmark 记录
├── test_data/                                测试图、标签和板端可视化结果
└── tools/                                    资产校验和辅助工具
```

## 4. 模型转换

> 流程：PyTorch checkpoint 导出 ONNX。

在准备好导出依赖的环境中，从代码仓库根目录执行：

```bash
bash conversion/export_onnx.sh
```

脚本将新导出的 ONNX 和比较报告写入 `conversion/ignore/`，使用 UTC 时间戳区分运行；若输出文件已存在，脚本会停止，不覆盖已有文件。

- 原始权重：[conversion/assets/pt/googlenet-1378be20.pth](./conversion/assets/pt/googlenet-1378be20.pth)
- ONNX：[conversion/assets/onnx/googlenet_224_static_b1.onnx](./conversion/assets/onnx/googlenet_224_static_b1.onnx)
- 资产大小与 SHA-256：[conversion/assets/MANIFEST.txt](./conversion/assets/MANIFEST.txt)

## 5. 模型编译

> 流程：ONNX 编译为 BSTNNX FP16，目标芯片 NX-7100-D032-L。

在准备好 NX-7100-D032-L `bst_run` 工具链的环境中，从代码仓库根目录执行。该命令编译仓库内已归档的 ONNX，输出到新建运行目录：

```bash
(
  set -e
  MODEL=conversion/assets/onnx/googlenet_224_static_b1.onnx
  test -f "$MODEL"
  mkdir -p conversion/output/a2000l
  RUN_DIR="conversion/output/a2000l/reproduce_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir "$RUN_DIR"
  bst_run -m="$MODEL" -r="$RUN_DIR/result" -it=f16 -t=A2000L -ss --no-color
)
```

上述导出和编译分别验证导出入口及已归档 ONNX 的编译；编译命令不使用刚导出的文件。

本次 `compile`、`dagdump`、`happy`、`op_pack` 均为 PASS；`-ss` 跳过 simulator，编译期 `sim` 和 `compare` 为 SKIP。编译器 reference 输入和输出已生成。

- 完整模型包：[model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz](./model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz)
- SHA-256：`396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341`

## 6. 板端测试

> 测试环境：NX-7100-D032-L aarch64，`libbsnnrt v1.5.7`。

在板端的代码仓库根目录下新建 `board_model/` 工作目录，并手动解压完整模型包。`board_model/` 不得与已有目录同名：

```bash
unset MODEL IMAGE LABELS
if mkdir board_model && \
   tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C board_model; then
  MODEL=./board_model/googlenet_224_static_b1/metadata.bin
  IMAGE=./test_data/input_original.jpg
  LABELS=./test_data/imagenet_labels.txt
else
  printf '模型工作目录创建或解压失败，请使用新目录。\n' >&2
fi
```

### 6.1 C++ demo

输出目录 `results/c` 必须是不存在的新目录；重新运行时为 `--output` 选择其他新目录。

```bash
./runtime/cpp/googlenet_app --model "$MODEL" --image "$IMAGE" \
  --labels "$LABELS" --output ./results/c --topk 5
```

### 6.2 Python demo

输出目录 `results/python` 必须是不存在的新目录；重新运行时为 `--output` 选择其他新目录。

```bash
PYTHONPATH=./runtime/python python3 runtime/python/googlenet_app.py \
  --model "$MODEL" --image "$IMAGE" --labels "$LABELS" \
  --output ./results/python --topk 5
```

### 6.3 纯推理 FPS

若 `bsnn-sampbench` 不在板端 `PATH` 中，执行前将 `BENCH` 环境变量设置为该工具的实际路径。

```bash
BENCH="${BENCH:-bsnn-sampbench}"
"$BENCH" -m "$MODEL" -l 100 -p 4
```

## 7. 可视化示例

输入：[test_data/input_original.jpg](./test_data/input_original.jpg)。

| | 文件 |
|---|---|
| C++ demo 输出 | [test_data/googlenet_c_a2000l.jpg](./test_data/googlenet_c_a2000l.jpg) |
| Python demo 输出 | [test_data/googlenet_python_a2000l.jpg](./test_data/googlenet_python_a2000l.jpg) |

复现命令见[板端测试](#6-板端测试)。

## 8. 验证标准

在同一编译 reference 输入下，比较原始权重 FP32 CPU 推理结果和板端 FP16 输出。

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

| 模型 | 余弦相似度 | MAE |
|---|---:|---:|
| `googlenet_224_static_b1` | 0.9999981144107168 | 0.001646183494478464 |

板端 `bsnn-sampbench -c` 报告 `bit-exact match`；板端保存的 `logits` 与编译 reference 逐字节一致。

## 9. 许可

- **代码/配置/文档**（runtime、conversion、evaluator、tools）：Apache-2.0，见 [LICENSE](./LICENSE)。
- **模型权重**（model/ 编译包及上游 .pt/.onnx）：遵循 torchvision GoogLeNet 源码及模型权重的许可与商业授权要求。
