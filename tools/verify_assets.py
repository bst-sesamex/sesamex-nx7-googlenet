#!/usr/bin/env python3
"""Verify checkpoint and ONNX assets against conversion/assets/MANIFEST.txt."""

import argparse
import hashlib
import re
import sys
from pathlib import Path


DIGEST = re.compile(r"^[0-9a-f]{64}$")
ASSET_DIRS = ("pt", "onnx")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_manifest(path):
    entries = {}
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        fields = text.split()
        if len(fields) != 3:
            raise ValueError(f"manifest line {line_number}: expected path, size and SHA-256")
        name, size_text, digest = fields
        parts = Path(name).parts
        if len(parts) != 2 or parts[0] not in ASSET_DIRS or parts[1] in (".", ".."):
            raise ValueError(f"manifest line {line_number}: invalid asset path {name}")
        if not size_text.isdecimal() or not DIGEST.fullmatch(digest):
            raise ValueError(f"manifest line {line_number}: invalid size or SHA-256")
        if name in entries:
            raise ValueError(f"manifest line {line_number}: duplicate path {name}")
        entries[name] = (int(size_text), digest)
    if not entries:
        raise ValueError("manifest contains no asset entries")
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parent.parent,
                        help="repository directory; defaults to the parent of tools/")
    args = parser.parse_args()
    assets = args.repo / "conversion" / "assets"
    try:
        entries = read_manifest(assets / "MANIFEST.txt")
    except (OSError, ValueError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1

    failures = []
    for name, (expected_size, expected_hash) in sorted(entries.items()):
        path = assets / name
        try:
            if path.is_symlink() or not path.is_file():
                raise ValueError("missing or not a regular file")
            size = path.stat().st_size
            if size != expected_size:
                raise ValueError(f"size {size} != {expected_size}")
            if sha256(path) != expected_hash:
                raise ValueError("SHA-256 mismatch")
            print(f"PASS {name}")
        except (OSError, ValueError) as error:
            failures.append(f"{name}: {error}")

    for directory in ASSET_DIRS:
        folder = assets / directory
        if not folder.is_dir() or folder.is_symlink():
            failures.append(f"{directory}/: missing or not a regular directory")
            continue
        for path in sorted(folder.iterdir()):
            name = f"{directory}/{path.name}"
            if name not in entries:
                failures.append(f"{name}: not in manifest")

    for failure in failures:
        print(f"FAIL {failure}", file=sys.stderr)
    print(f"Checked {len(entries)} manifest entries; errors: {len(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
