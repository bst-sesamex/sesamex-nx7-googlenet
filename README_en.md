[简体中文](./README.md) | English

# sesamex-nx7-googlenet

An image-classification deployment project for GoogLeNet (Inception v1) on BST **NX-7100-D032-L**. It includes one BSTNNX FP16 model package and C/C++ and Python single-image classification applications.

- **Purpose**: ImageNet-1K single-image classification, producing Top-5 classes and probabilities.
- **Upstream**: torchvision GoogLeNet; the original checkpoint is `googlenet-1378be20.pth`.
- **Toolchain**: Model compilation used the `bst_ai_tools_2.2.0-a2000l` container (image `bst_ai_tools:2.2.0-a2000l`, BSTNNX `0.0.17-prod`); the C/C++ application was cross-compiled using the `hanhai-sdk-manager-25-a2000l` container, NX-7100-D032-L SDK and AArch64 GNU C++ compiler `13.3.0`.
- **Board runtime**: `libbsnnrt v1.5.7`, NX-7100-D032-L aarch64.

## Models & parameters

| Parameter | Value |
|---|---|
| Input | `[1,3,224,224]`, FP16, NCHW; the image is center-square cropped, resized, converted from BGR to RGB and normalized |
| Output | `logits`, `[1,1000]`, FP16, NCHW compact |
| Post-processing | CPU: convert FP16 logits to FP32 → softmax → Top-5 |
| Number of classes | 1000 (ImageNet-1K) |
| Precision | FP16 |
| Batch | 1 |

External image preprocessing is `(pixel/255 - 0.5) / 0.5`; the model retains its internal `transform_input=True`.

## Supported models & on-board FPS

> Test conditions: NX-7100-D032-L, `bsnn-sampbench`, batch 1, loop 100, parallel frame 4, compare disabled.

| Model | FPS |
|---|---:|
| `googlenet_224_static_b1` | **2640.05** |

The board benchmark's pure-inference throughput excludes application image preprocessing and visualization time.

## Layout

```text
├── README.md / README_cn.md / README_en.md   Chinese / Chinese / English
├── use.md                                    Directory guide
├── runtime_envs.md                           Board and toolchain environments
├── LICENSE                                   License information
├── manifest.yaml                             Model and asset checksums
├── conversion/                               Checkpoint export, ONNX and compilation guide
├── model/a2000l/                            NX-7100-D032-L model tgz package
├── runtime/cpp/                              C/C++ on-board application
├── runtime/python/                           Python on-board application
├── evaluator/                                FP32 CPU and board output comparison
├── benchmarks/                               On-board benchmark records
├── test_data/                                Test image, labels and board visualizations
└── tools/                                    Asset verification and helper tools
```

## Conversion

> Pipeline: export the PyTorch checkpoint to ONNX.

With the export dependencies prepared, run from the code repository root:

```bash
bash conversion/export_onnx.sh
```

The script writes the newly exported ONNX and comparison report to `conversion/ignore/`, using a UTC timestamp to distinguish runs. If an output file already exists, the script stops without overwriting it.

- Original checkpoint: [conversion/assets/pt/googlenet-1378be20.pth](./conversion/assets/pt/googlenet-1378be20.pth)
- ONNX: [conversion/assets/onnx/googlenet_224_static_b1.onnx](./conversion/assets/onnx/googlenet_224_static_b1.onnx)
- Asset sizes and SHA-256: [conversion/assets/MANIFEST.txt](./conversion/assets/MANIFEST.txt)

## Compile

> Pipeline: compile ONNX to BSTNNX FP16 for NX-7100-D032-L.

With an NX-7100-D032-L `bst_run` toolchain prepared, run from the code repository root. This command compiles the ONNX archived in the repository into a new run directory:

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

The export and compile commands separately exercise the export entry point and compilation of the archived ONNX; the compile command does not use the newly exported file.

For this run, `compile`, `dagdump`, `happy` and `op_pack` all reported PASS. `-ss` skips the simulator, so compile-time `sim` and `compare` were SKIP. Compiler reference input and output were generated.

- Complete model package: [model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz](./model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz)
- SHA-256: `396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341`

## On-board test

> Test environment: NX-7100-D032-L aarch64, `libbsnnrt v1.5.7`.

From the repository root on the board, create a new `board_model/` working directory and manually extract the complete model package. The `board_model/` directory must not already exist:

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

The output directory `results/c` must not already exist; choose another new directory for `--output` when rerunning.

```bash
./runtime/cpp/googlenet_app --model "$MODEL" --image "$IMAGE" \
  --labels "$LABELS" --output ./results/c --topk 5
```

### 6.2 Python demo

The output directory `results/python` must not already exist; choose another new directory for `--output` when rerunning.

```bash
PYTHONPATH=./runtime/python python3 runtime/python/googlenet_app.py \
  --model "$MODEL" --image "$IMAGE" --labels "$LABELS" \
  --output ./results/python --topk 5
```

### 6.3 Pure-inference FPS

If `bsnn-sampbench` is not in the board's `PATH`, set the `BENCH` environment variable to the tool's actual path before running the command.

```bash
BENCH="${BENCH:-bsnn-sampbench}"
"$BENCH" -m "$MODEL" -l 100 -p 4
```

## Visual example

Input: [test_data/input_original.jpg](./test_data/input_original.jpg).

| | File |
|---|---|
| C++ demo output | [test_data/googlenet_c_a2000l.jpg](./test_data/googlenet_c_a2000l.jpg) |
| Python demo output | [test_data/googlenet_python_a2000l.jpg](./test_data/googlenet_python_a2000l.jpg) |

See [On-board test](#on-board-test) for reproduction commands.

## Validation standard

Compare the original checkpoint FP32 CPU inference output against the board FP16 output using the same compiler reference input.

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

| Model | Cosine similarity | MAE |
|---|---:|---:|
| `googlenet_224_static_b1` | 0.9999981144107168 | 0.001646183494478464 |

On the board, `bsnn-sampbench -c` reported `bit-exact match`; the saved board `logits` matched the compiler reference byte for byte.

## License

- **Code / configuration / documentation** (`runtime`, `conversion`, `evaluator`, `tools`): Apache-2.0; see [LICENSE](./LICENSE).
- **Model weights** (compiled packages in `model/` and upstream `.pt`/`.onnx`): subject to the license and commercial authorization requirements of the torchvision GoogLeNet source and model weights.
