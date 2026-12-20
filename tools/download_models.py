"""서버 첫 요청이 느려지지 않도록 모든 모델을 미리 받는다.
  python -m tools.download_models [--skip-asr] [--skip-llm]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server import config  # noqa: E402
from server.detector import _parse_spec, ensure_onnx_file  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-asr", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    a = ap.parse_args()
    from huggingface_hub import snapshot_download

    for spec in config.ONNX_MODELS:
        repo, filename, rev = _parse_spec(spec)
        print("detector ready:", repo, "→", ensure_onnx_file(repo, filename, rev))
    if not a.skip_asr:
        print("ASR:", snapshot_download(config.ASR_MODEL, token=config.HF_TOKEN))
    if not a.skip_llm:
        print("LLM:", snapshot_download(config.EXPLAINER_LOCAL_MODEL, token=config.HF_TOKEN))


if __name__ == "__main__":
    main()
