[简体中文](./README.md) | English

# conversion — Model compilation

> Pipeline: export the PyTorch checkpoint to ONNX, then use the NX-7100-D032-L toolchain to compile a BSTNNX FP16 model package.

```
.pth --export_onnx.py--> .onnx --bst_run -ss--> <weight-name>_compile/<RUN_ID>/result/
```

| File | Purpose |
|---|---|
| `export_onnx.py` | Export GoogLeNet with opset 17, input `[1,3,224,224]`, and logits output |
| `assets/pt/`, `assets/onnx/` | Original checkpoint and exported ONNX |
| `assets/MANIFEST.txt` | File sizes and SHA-256 values of the original checkpoint and ONNX |
| `export_onnx.sh` | Export ONNX using the default parameters and compare PyTorch with ONNX Runtime output |

## Usage

Run the following commands from the repository's `conversion/` directory. The export environment uses Python 3.10.22, PyTorch 2.6.0, torchvision 0.21.0, NumPy 1.26.4, ONNX 1.16.2 and ONNX Runtime 1.18.1. Model compilation uses the NX-7100-D032-L `bst_run` toolchain; run export and compilation in their respective tool environments.

```bash
# 1. Compute the checkpoint and ONNX checksums and compare them with assets/MANIFEST.txt
sha256sum assets/pt/googlenet-1378be20.pth assets/onnx/googlenet_224_static_b1.onnx

# 2. Reproduce ONNX export in the export environment; write new files under ignore/
mkdir -p ignore
EXPORT_ID="reexport_$(date -u +%Y%m%dT%H%M%SZ)"
python3 export_onnx.py --weights assets/pt/googlenet-1378be20.pth \
  --output "ignore/${EXPORT_ID}.onnx" \
  --report "ignore/${EXPORT_ID}_validation.json" \
  --batch-size 1 --height 224 --width 224 --opset 17 --seed 0

# 3. Compile in the NX-7100-D032-L bst_run environment into a new weight compilation run directory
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

# 4. Check the checksum of the model package archived in the repository
sha256sum ../model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz
```

The export and compilation commands use new files or a new run directory and do not overwrite existing assets. Step 2 creates a new ONNX; step 3 compiles the ONNX archived in the repository, not the newly exported file. Step 4 checks the model package archived in the repository, not the new output from step 3. Its SHA-256 is `396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341`.

Compile command inside the step 3 subshell (`MODEL` and `RUN_DIR` are defined only inside that subshell):

```bash
bst_run -m="$MODEL" -r="$RUN_DIR/result" -it=f16 -t=A2000L -ss --no-color
```

- `-it=f16`: compile in FP16; `-t=A2000L`: select the target chip.
- `-ss`: skip the simulator. This run did not use `-sr`, and the compiler generated reference input and output.
- In this run, `compile`, `dagdump`, `happy` and `op_pack` were PASS; `sim`, compile-time `compare` and compile-time `onboard` were SKIP. The model package is stored at [model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz](../model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz).

## Notes

- The exporter strictly loads the original checkpoint, removes the auxiliary heads and calls `eval()`; the model retains its internal `transform_input=True`.
- For a fixed random FP32 input, PyTorch and ONNX Runtime output comparison produced cosine `0.9999999999994259` and MAE `1.0532625019550324e-06`.
- The on-board `bsnn-sampbench` performance test recorded FPS `2640.05`; the board tool reported a bit-exact match. These results come from performance mode and reference-comparison mode, respectively, and are not simulator comparison results.
