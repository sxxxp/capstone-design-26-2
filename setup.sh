#!/usr/bin/env bash
# Python 3.12+ 권장 (3.14 확인). fairseq 불필요 — 탐지 모델은 ONNX 로 onnxruntime 에서 실행.
#   python -m venv .venv && source .venv/bin/activate   (Windows: .venv\Scripts\activate)
set -euo pipefail

# GPU 용 torch (CUDA 13.0 빌드). CPU 만 쓸 거면 이 줄을 빼고 requirements 의 onnxruntime-gpu → onnxruntime
python -m pip install --upgrade pip
pip install torch --index-url "${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
pip install -r requirements.txt

# 모델 미리 받기 (XLSR-SLS ONNX 1.36 GB + Whisper + EXAONE)
python -m tools.download_models
