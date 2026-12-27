#!/bin/sh
# Beat This! final0 ONNX (MIT, CPJKU/beat_this, Foscarin et al. ISMIR 2024)
# MODEL_VARIANT=q8 (default): int8-quantized MatMuls, 23 MB — the same
# file Beatify ships/downloads as its Standard model, fetched from the
# Beatify repo's raw asset (same mechanism AutomixModels.kt uses).
# MODEL_VARIANT=fp32: full precision, 83 MB, for Oracle/phone hosts.
# Both are SHA-256 pinned; a mismatch fails the build, never runs.
# Models land in models/ next to this script (and analysis.py), which
# resolves them relative to its own directory, not the caller's CWD.
set -e
cd "$(dirname "$0")"
mkdir -p models
VARIANT="${MODEL_VARIANT:-q8}"
if [ "$VARIANT" = "fp32" ]; then
  curl -fL -o models/beat_this_final0.onnx \
    https://huggingface.co/Chokkov/beat-this-onnx/resolve/main/beat_this_final0.onnx
  echo "a7e2c68b27f9db6a73416017f784ea8551a01373f4955a98db018827760c4a14  models/beat_this_final0.onnx" | sha256sum -c -
elif [ "$VARIANT" = "q8" ]; then
  curl -fL -o models/beat_this_final0_q8.onnx \
    https://raw.githubusercontent.com/unitymayank/Beatify/main/app/src/main/assets/beat_this_final0_q8.onnx
  echo "7801f9c1adfd5ff193f37ececa3320bf1fda1ddee2bf7de341cea4c25ffd0acd  models/beat_this_final0_q8.onnx" | sha256sum -c -
else
  echo "unknown MODEL_VARIANT: $VARIANT (expected q8 or fp32)" >&2
  exit 1
fi
