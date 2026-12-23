[简体中文](./use.md) | English

# use — Directory guide

1. `model/`
   - `a2000l/googlenet_224_static_b1/` contains the complete GoogLeNet NX-7100-D032-L BSTNNX FP16 model package `googlenet_224_static_b1.tgz`.
2. `runtime/`
   - `cpp/` contains the C++ on-board application, source code and cross-compilation entry point; `python/` contains the Python on-board application and BSNN runtime wrapper.
3. `conversion/`
   - Contains the original checkpoint, ONNX, export scripts, asset size and SHA-256 manifest, and model conversion documentation.
4. `evaluator/`
   - Contains the numerical comparison script and documentation for original-model FP32 CPU output versus board FP16 output, including cosine similarity and MAE.
5. `benchmarks/`
   - Contains NX-7100-D032-L on-board FPS test results and reproduction instructions.
6. `test_data/`
   - Contains the test image, ImageNet-1K labels, C++ and Python on-board visualizations, and the reference input, CPU output and board output used for numerical comparison.
7. `tools/`
   - Contains integrity verification scripts and instructions for model packages and conversion assets.
