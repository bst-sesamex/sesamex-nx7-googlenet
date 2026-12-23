[简体中文](./README.md) | English

# evaluator — Accuracy validation

> Compare GoogLeNet original-checkpoint FP32 CPU output with NX-7100-D032-L board FP16 output using the same input. The metrics are cosine similarity and MAE.

## Validation standard

This comparison uses one compiler reference input tensor with shape `[1,3,224,224]`, NCHW layout and little-endian FP16 format. The CPU converts the input values to FP32 and runs inference using the original checkpoint; the board runs FP16 inference on the same input. The compared output is `logits` with shape `[1,1000]`.

`MAE = (1/N) Σ |xᵢ − yᵢ|`

`cosine = x·y / (‖x‖₂ · ‖y‖₂)`

Both outputs are converted to FP64 before comparison. Cosine similarity is recorded as `null` for a zero-norm tensor. This run reports measured values without setting a universal pass threshold.

## Results

| Model | Cosine similarity | MAE |
|---|---:|---:|
| `googlenet_224_static_b1` | 0.9999981144107168 | 0.001646183494478464 |

> Test conditions: NX-7100-D032-L, one compiler reference input, original-model FP32 CPU output compared with board FP16 output. This result does not represent ImageNet dataset accuracy.

## Usage

The following files are included in the code repository:

- Validation script: [eval_validate.py](./eval_validate.py);
- Original checkpoint: [googlenet-1378be20.pth](../conversion/assets/pt/googlenet-1378be20.pth);
- Compiler reference input: [googlenet_reference_input_fp16.bin](../test_data/googlenet_reference_input_fp16.bin);
- Saved FP32 CPU output: [googlenet_cpu_logits_fp32.bin](../test_data/googlenet_cpu_logits_fp32.bin);
- Saved FP16 board output: [googlenet_board_logits_fp16.bin](../test_data/googlenet_board_logits_fp16.bin).

Run from the code repository root. Recalculating metrics from saved outputs requires Python 3 and NumPy; rerunning CPU inference additionally requires PyTorch and torchvision. This run used PyTorch 2.6.0, torchvision 0.21.0 and NumPy 1.26.4.

```bash
(
  set -euo pipefail
  # Create a new validation directory and preserve previous results
  RESULT_DIR="./evaluator_run_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir "$RESULT_DIR"

  # 1. Recalculate the original comparison metrics from archived CPU and board outputs
  python3 evaluator/eval_validate.py \
    --cpu test_data/googlenet_cpu_logits_fp32.bin \
    --board test_data/googlenet_board_logits_fp16.bin \
    --output "$RESULT_DIR/archived_metrics.json"

  # 2. Rerun CPU FP32 inference using the original checkpoint and the same reference input
  python3 evaluator/eval_validate.py \
    --weights conversion/assets/pt/googlenet-1378be20.pth \
    --input test_data/googlenet_reference_input_fp16.bin \
    --board test_data/googlenet_board_logits_fp16.bin \
    --save-cpu "$RESULT_DIR/cpu_logits_fp32.bin" \
    --output "$RESULT_DIR/recomputed_metrics.json"
)
```

The archived CPU output came from FP32 inference using the original project source and checkpoint. The rerun entry uses the installed torchvision GoogLeNet implementation and strictly loads the same checkpoint. Both methods compare against the same archived board output. The script checks tensor size and finite values; the input provenance and file identities are established by the archived records and SHA-256 checksums.
