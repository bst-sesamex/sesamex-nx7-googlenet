#!/usr/bin/env python3
"""Verify model packages against the repository manifest.yaml."""

import argparse
import hashlib
import re
import sys
from pathlib import Path, PurePosixPath

try:
    import yaml
except ImportError:
    print("ERROR: PyYAML is required to read manifest.yaml", file=sys.stderr)
    raise SystemExit(1)


DIGEST = re.compile(r"^[0-9a-f]{64}$")


def read_entries(manifest):
    data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
    chips = data["task"]["chips"]
    if not isinstance(chips, dict) or not chips:
        raise ValueError("task.chips must be a non-empty mapping")
    entries = {}
    for chip, variants in chips.items():
        if not isinstance(chip, str) or not isinstance(variants, list) or not variants:
            raise ValueError("each chip must have a non-empty variant list")
        for variant in variants:
            name = variant["variant"]
            files = variant["files"]
            if not isinstance(name, str) or not isinstance(files, list) or not files:
                raise ValueError("each variant must have a name and non-empty files list")
            for item in files:
                path = item["path"]
                size = item["size"]
                digest = item["sha256"]
                if not isinstance(path, str):
                    raise ValueError("model path must be a string")
                parts = PurePosixPath(path).parts
                if (len(parts) != 4 or parts[:3] != ("model", chip, name)
                        or path != "/".join(parts) or not parts[-1].endswith(".tgz")
                        or any(part in (".", "..") for part in parts)):
                    raise ValueError(f"invalid model package path: {path}")
                if type(size) is not int or size < 0 or not isinstance(digest, str) or not DIGEST.fullmatch(digest):
                    raise ValueError(f"invalid size or SHA-256: {path}")
                if path in entries:
                    raise ValueError(f"duplicate model package: {path}")
                entries[path] = (size, digest)
    return entries


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="repository directory; defaults to the parent of tools/")
    repo = parser.parse_args().repo
    try:
        entries = read_entries(repo / "manifest.yaml")
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError) as error:
        print(f"ERROR: invalid manifest: {error}", file=sys.stderr)
        return 1

    failures = []
    for name, (size, digest) in sorted(entries.items()):
        path = repo.joinpath(*PurePosixPath(name).parts)
        try:
            if any((repo.joinpath(*PurePosixPath(name).parts[:i])).is_symlink()
                   for i in range(1, len(PurePosixPath(name).parts) + 1)):
                raise ValueError("symbolic link in model path")
            if not path.is_file():
                raise ValueError("missing or not a regular file")
            if path.stat().st_size != size:
                raise ValueError("size mismatch")
            if sha256(path) != digest:
                raise ValueError("SHA-256 mismatch")
            print(f"PASS {name}")
        except (OSError, ValueError) as error:
            failures.append(f"{name}: {error}")

    model_root = repo / "model"
    if not model_root.is_dir() or model_root.is_symlink():
        failures.append("model/: missing or not a regular directory")
    else:
        try:
            for path in sorted(model_root.rglob("*")):
                if path.is_symlink() or path.is_file():
                    name = path.relative_to(repo).as_posix()
                    if name not in entries:
                        failures.append(f"{name}: not in manifest")
        except OSError as error:
            failures.append(f"model/: {error}")

    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    print(f"Checked {len(entries)} model packages; errors: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
