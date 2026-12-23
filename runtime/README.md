简体中文 | [English](./README_en.md)

# runtime — 板端部署 demo

> 目标芯片 **NX-7100-D032-L**，C++ 与 Python 分类应用使用同一套 GoogLeNet FP16 模型包。

| 目录 | 说明 |
|---|---|
| `cpp/` | C++ 单张图像分类应用，链接 BSNN runtime 与 OpenCV |
| `python/` | Python 单张图像分类应用，通过 ctypes 调用 BSNN runtime |

## C++ demo

交叉编译时，先在 NX-7100-D032-L SDK 环境中初始化工具链，使 `SDKTARGETSYSROOT`、`CC` 和 `CXX` 可用，并准备 CMake、BSNN 及 OpenCV 4.6 目标库。从代码仓库根目录执行：

```bash
bash runtime/cpp/build.sh
```

脚本默认使用 `runtime/cpp/include/` 中的 OpenCV 头文件，并在新的 `runtime/cpp/build/` 目录生成 `googlenet_app`；若该构建目录已存在，脚本会退出，不会覆盖。当前 CMake 配置从 SDK sysroot 的 `usr/lib/aarch64-linux-gnu/` 查找 OpenCV `core`、`imgproc`、`imgcodecs` 的 `.so.406` 库，以及 `blas/libblas.so.3` 和 `lapack/liblapack.so.3`；目标 SDK 须提供这些路径和库。仓库源码已交叉编译成功，但新构建的可执行文件与下方使用的现有文件哈希不同，尚未进行板端验证。

在板端准备 BSNN runtime 和 OpenCV 4.6 运行库，从代码仓库根目录执行：

```bash
(
  set -euo pipefail
  # 校验并解压完整模型包到新建的运行目录
  printf '%s  %s\n' \
    '396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341' \
    'model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz' | sha256sum -c -
  mkdir ./runtime_c_run
  tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C ./runtime_c_run

  # 对一张图片执行 Top-5 分类并保存日志
  set +e
  ./runtime/cpp/googlenet_app \
    --model ./runtime_c_run/googlenet_224_static_b1/metadata.bin \
    --image ./test_data/input_original.jpg \
    --labels ./test_data/imagenet_labels.txt \
    --output ./runtime_c_run/output --topk 5 \
    2>&1 | tee ./runtime_c_run/run.log
  status=("${PIPESTATUS[@]}")
  printf 'app_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > ./runtime_c_run/exit_status.txt
  (( status[0] == 0 && status[1] == 0 ))
)
```

`runtime_c_run/` 必须是不存在的新目录；应用输出位于其 `output/` 子目录，包含 `top5.json`、`result_panel.jpg`、输入输出 tensor 和 `timing.json`。

## Python demo

在板端准备 Python 3、NumPy、OpenCV 和 BSNN runtime，从代码仓库根目录执行：

```bash
(
  set -euo pipefail
  # 校验并解压完整模型包到新建的运行目录
  printf '%s  %s\n' \
    '396766be050fc61ff3d2d66e102665574dcd29a71dfc321f646f677b1979f341' \
    'model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz' | sha256sum -c -
  mkdir ./runtime_python_run
  tar -xzf model/a2000l/googlenet_224_static_b1/googlenet_224_static_b1.tgz -C ./runtime_python_run

  # 对一张图片执行 Top-5 分类并保存日志
  set +e
  python3 ./runtime/python/googlenet_app.py \
    --model ./runtime_python_run/googlenet_224_static_b1/metadata.bin \
    --image ./test_data/input_original.jpg \
    --labels ./test_data/imagenet_labels.txt \
    --output ./runtime_python_run/output --topk 5 \
    2>&1 | tee ./runtime_python_run/run.log
  status=("${PIPESTATUS[@]}")
  printf 'app_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" \
    > ./runtime_python_run/exit_status.txt
  (( status[0] == 0 && status[1] == 0 ))
)
```

`runtime_python_run/` 必须是不存在的新目录；应用输出位于其 `output/` 子目录。示例图片 [test_data/input_original.jpg](../test_data/input_original.jpg) 是先前板端应用保存的重编码图片。
