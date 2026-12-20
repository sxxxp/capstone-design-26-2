"""torch 없이 돌아가는 파이프라인 테스트 (mock detector + template explainer).
실행: DETECTOR_BACKEND=mock ASR=off EXPLAINER=template python -m pytest -q tests  (또는 python tests/test_pipeline.py)"""
import os
import sys

os.environ.setdefault("DETECTOR_BACKEND", "mock")
os.environ.setdefault("ASR", "off")
os.environ.setdefault("EXPLAINER", "template")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json  # noqa: E402
import tempfile  # noqa: E402

import numpy as np  # noqa: E402

from server import forensics  # noqa: E402
from server.pipeline import analyze_bytes  # noqa: E402
from server.spectral import istft, stft  # noqa: E402
from tools.make_demo_audio import make  # noqa: E402


def test_stft_roundtrip():
    y = np.random.default_rng(0).standard_normal(16000).astype(np.float32)
    f, t, Z = stft(y, 16000, 512, 128)
    y2 = istft(Z, 16000, 512, 128, len(y))
    assert np.max(np.abs(y - y2)) < 1e-4


def test_yin_accuracy():
    sr = 16000
    t = np.arange(sr) / sr
    y = sum(np.sin(2 * np.pi * 137.0 * k * t) / k for k in range(1, 8))
    _, f0, conf = forensics.yin_f0(y, sr)
    good = f0[conf < 0.3]
    assert good.size > 50 and abs(np.median(good) - 137.0) < 0.5


def run_demo():
    path = os.path.join(tempfile.mkdtemp(), "demo.wav")
    make(path)
    with open(path, "rb") as fh:
        return analyze_bytes(fh.read(), "demo.wav")


def test_pipeline_finds_splice():
    r = run_demo()
    json.dumps(r)  # 직렬화 가능
    assert r["regions"], "의심 영역이 있어야 함"
    top = r["regions"][0]
    assert top["t_start"] >= 3.0, top          # 합성 구간
    assert top["f_lo"] >= 4500 and top["f_hi"] <= 6000, top  # 5.2 kHz 아티팩트 대역
    flags = {c["id"]: c["flag"] for c in r["cues"]}
    assert flags["bw_consistency"] == "suspicious"
    assert r["explanation"]["grounding"]["ok"], r["explanation"]["grounding"]


if __name__ == "__main__":
    test_stft_roundtrip()
    test_yin_accuracy()
    r = run_demo()
    print(json.dumps({k: r[k] for k in ("overall", "regions", "cues", "band_summary", "meta")},
                     ensure_ascii=False, indent=1))
    print(r["explanation"]["text"])
    print(r["explanation"]["grounding"])
