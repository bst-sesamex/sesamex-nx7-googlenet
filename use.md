简体中文 | [English](./use_en.md)

# use — 目录说明

1. `model/`
   - `a2000l/googlenet_224_static_b1/` 保存 GoogLeNet NX-7100-D032-L BSTNNX FP16 完整模型包 `googlenet_224_static_b1.tgz`。
2. `runtime/`
   - `cpp/` 保存 C++ 板端应用、源码和交叉编译入口；`python/` 保存 Python 板端应用和 BSNN runtime 封装。
3. `conversion/`
   - 保存原始权重、ONNX、导出脚本、资产大小及 SHA-256 清单和模型转换说明。
4. `evaluator/`
   - 保存原始模型 FP32 CPU 输出与板端 FP16 输出的数值比较脚本及说明，包括 cosine 和 MAE。
5. `benchmarks/`
   - 保存 NX-7100-D032-L 板端 FPS 测试结果和复现方法。
6. `test_data/`
   - 保存测试图像、ImageNet-1K 标签、C++ 和 Python 板端可视化结果，以及数值比较使用的 reference 输入、CPU 输出和板端输出。
7. `tools/`
   - 保存模型包和转换资产的完整性校验脚本及使用说明。
