#!/bin/zsh
set -eu
cd "$(dirname "$0")"
if [[ -x .venv/bin/python && -r local/bge/model_quantized.onnx ]]; then
  exec .venv/bin/python -m evidence serve --port 0 --graph --model local/bge --open
fi
exec python3 -m evidence serve --port 0 --open
