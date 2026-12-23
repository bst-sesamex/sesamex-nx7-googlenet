#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd -- "$HERE/../.." && pwd)"
MODEL="${1:?usage: bash run_demo.sh <metadata.bin> <image> <new-output-dir>}"
IMAGE="${2:?usage: bash run_demo.sh <metadata.bin> <image> <new-output-dir>}"
OUTPUT="${3:?usage: bash run_demo.sh <metadata.bin> <image> <new-output-dir>}"
LABELS="$REPO/test_data/imagenet_labels.txt"
ELF="${APP_ELF:-$HERE/googlenet_app}"
[[ -x "$ELF" && -f "$MODEL" && -f "$IMAGE" && -f "$LABELS" ]] || {
  printf 'Required application, model, image or labels are missing\n' >&2; exit 1;
}
[[ ! -e "$OUTPUT" && ! -L "$OUTPUT" ]] || { printf 'Output already exists\n' >&2; exit 1; }
PARENT="$(dirname -- "$OUTPUT")"
mkdir -p "$PARENT"
LOG_DIR="${OUTPUT}.logs"
mkdir "$LOG_DIR" || { printf 'Log directory already exists\n' >&2; exit 1; }
{
  printf 'command: '
  printf '%q ' "$ELF" --model "$MODEL" --image "$IMAGE" --labels "$LABELS" --output "$OUTPUT" --topk 5
  printf '\n'
} > "$LOG_DIR/command.txt"
set +e
"$ELF" --model "$MODEL" --image "$IMAGE" --labels "$LABELS" --output "$OUTPUT" --topk 5 \
  2>&1 | tee "$LOG_DIR/output.log"
status=("${PIPESTATUS[@]}")
set -e
printf 'app_exit=%s\ntee_exit=%s\n' "${status[0]}" "${status[1]}" > "$LOG_DIR/exit_status.txt"
if (( status[0] != 0 )); then exit "${status[0]}"; fi
if (( status[1] != 0 )); then exit "${status[1]}"; fi
