[简体中文](./README.md) | English

# tools — Helper scripts

| script | purpose |
|---|---|
| [verify_models.py](./verify_models.py) | Check the model package file set, sizes and SHA-256 values in `model/` against the root `manifest.yaml` |
| [verify_assets.py](./verify_assets.py) | Check the original checkpoint and ONNX file set, sizes and SHA-256 values against `conversion/assets/MANIFEST.txt` |

Typical flow:

```bash
# From the repository root: verify complete model packages
python3 tools/verify_models.py

# Verify the checkpoint and ONNX
python3 tools/verify_assets.py
```

- Both scripts perform read-only checks; they do not download, deploy, extract, overwrite or delete assets. They return 0 on success and a nonzero status when an error is found.
- `verify_models.py` requires Python 3 and PyYAML. It reads each chip variant's model package paths, sizes and SHA-256 values from `manifest.yaml`. It returns a nonzero status if a model package is missing, its size or digest differs, its path contains a symbolic link, `model/` contains an unregistered file, or the manifest format is invalid.
- `verify_assets.py` uses the Python 3 standard library. It returns a nonzero status if a listed checkpoint or ONNX file is missing, its size or SHA-256 differs, or `pt/` or `onnx/` contains an unregistered entry.
- Both scripts locate the repository root from their own location by default; use `--repo <repository-directory>` to select another repository. See [runtime_envs.md](../runtime_envs.md) for the board runtime environment and [benchmarks/README.md](../benchmarks/README.md) for test results.
