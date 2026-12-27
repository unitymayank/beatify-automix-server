#!/bin/sh
# Beat This! final0 ONNX (MIT, CPJKU/beat_this, Foscarin et al. ISMIR 2024)
set -e
mkdir -p models
curl -L -o models/beat_this_final0.onnx \
  https://huggingface.co/Chokkov/beat-this-onnx/resolve/main/beat_this_final0.onnx
echo "a7e2c68b27f9db6a73416017f784ea8551a01373f4955a98db018827760c4a14  models/beat_this_final0.onnx" | sha256sum -c -
