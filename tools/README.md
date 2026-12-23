简体中文 | [English](./README_en.md)

# tools — 辅助脚本

| 脚本 | 用途 |
|---|---|
| [verify_models.py](./verify_models.py) | 对照根目录 `manifest.yaml`，校验 `model/` 模型包的文件集合、大小与 SHA-256 |
| [verify_assets.py](./verify_assets.py) | 对照 `conversion/assets/MANIFEST.txt`，校验原始权重和 ONNX 的文件集合、大小与 SHA-256 |

典型流程：

```bash
# 从代码仓库根目录执行：校验完整模型包
python3 tools/verify_models.py

# 校验权重和 ONNX
python3 tools/verify_assets.py
```

- 两个脚本均为只读检查，不下载、部署、解压、覆盖或删除资产；成功返回 0，发现错误返回非零。
- `verify_models.py` 需要 Python 3 和 PyYAML，从 `manifest.yaml` 读取各芯片变体的模型包路径、大小和 SHA-256。模型包缺失、大小或摘要不符、模型路径含符号链接、`model/` 中存在未登记文件，或清单格式无效时返回非零。
- `verify_assets.py` 使用 Python 3 标准库。清单中的权重或 ONNX 缺失、文件大小或 SHA-256 不一致，以及 `pt/` 或 `onnx/` 中存在未登记条目时返回非零。
- 两个脚本默认从自身位置确定仓库根目录；也可使用 `--repo <仓库目录>` 指定待检查仓库。板端运行环境和测试结果分别见 [runtime_envs.md](../runtime_envs.md) 和 [benchmarks/README.md](../benchmarks/README.md)。
