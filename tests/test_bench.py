"""한국어 벤치마크 도구 테스트 (mock 탐지기, 네트워크 없음). 실행: python tests/test_bench.py"""
import os
import sys

os.environ.setdefault("DETECTOR_BACKEND", "mock")
os.environ.setdefault("ASR", "off")
os.environ.setdefault("EXPLAINER", "template")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tempfile  # noqa: E402

import numpy as np  # noqa: E402

from tools import bench_ko, bench_make  # noqa: E402

SR = 16000


def _speech(sec, seed, f0=140.0):
    """쉼이 섞인 유성음 비슷한 신호."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(sec * SR)) / SR
    y = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 1.3 * t) > -0.3).astype(float)
    return (0.1 * y * env + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def _artifact(sec, seed):
    """mock 탐지기가 가짜로 보는 신호: 5 kHz 톤."""
    t = np.arange(int(sec * SR)) / SR
    return (_speech(sec, seed, 210.0) + 0.05 * np.sin(2 * np.pi * 5000 * t)).astype(np.float32)


def test_metrics():
    assert bench_ko.eer([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 0.0
    assert abs(bench_ko.eer([0, 0, 1, 1], [0.9, 0.8, 0.1, 0.2]) - 1.0) < 1e-9
    assert bench_ko.auc([0, 1], [0.2, 0.7]) == 1.0
    assert bench_ko.eer([1, 1], [0.1, 0.2]) != bench_ko.eer([1, 1], [0.1, 0.2])  # nan
    assert bench_ko.parse_segments(bench_ko.format_segments([(1.2, 2.05)])) == [(1.2, 2.05)]


def test_xai_localization():
    edges = [(i * 0.5, (i + 1) * 0.5) for i in range(8)]
    score = np.zeros(8)
    score[3] = 2.0
    m = bench_ko.xai_localization(edges, score, [(1.5, 2.0)], [{"t_start": 1.5, "t_end": 2.0}])
    assert m["hit_top1"] and m["cell_auc"] == 1.0 and abs(m["region_iou"] - 1.0) < 1e-9
    assert abs(m["chance"] - 1 / 8) < 1e-9
    m = bench_ko.xai_localization(edges, -score, [(1.5, 2.0)])
    assert not m["hit_top1"] and m["region_iou"] == 0.0


def test_splice_labels():
    rng = np.random.default_rng(0)
    host, donor = _speech(6, 1), _artifact(3, 2)
    y, (t0, t1) = bench_make.splice(host, donor, 1.0, rng)
    assert len(y) == len(host) and abs((t1 - t0) - 1.0) < 1e-3
    a, b = int(t0 * SR), int(t1 * SR)
    assert np.allclose(y[:a - 1], host[:a - 1]) and np.allclose(y[b + 1:], host[b + 1:])
    assert not np.allclose(y[a + 200:b - 200], host[a + 200:b - 200])


def test_codecs_keep_length():
    y = _speech(2, 3)
    rng = np.random.default_rng(0)
    for name in ("g711", "opus12k", "opus12k_loss5", "g722"):
        z = bench_make.CODECS[name](y, rng)
        assert len(z) == len(y) and np.isfinite(z).all(), name
        # 코덱을 거쳐도 파형이 크게 어긋나지 않음 (지연 보정 확인)
        c = np.corrcoef(y, z)[0, 1]
        assert c > 0.3, (name, c)


def test_call_chunks_skip_beep_and_wideband():
    """1 kHz 삐와 8 kHz 이상 대역(안내 멘트)을 빼고, 이어 붙이지 않고 연속 구간만 돌려준다."""
    sr = 44100
    rng = np.random.default_rng(0)

    def call(sec):  # 4 kHz 이하로 제한한 말소리 비슷한 신호
        from scipy.signal import butter, sosfilt
        t = np.arange(int(sec * sr)) / sr
        x = sum(np.sin(2 * np.pi * 150 * k * t) / k for k in range(1, 20)) * (np.sin(2 * np.pi * 2 * t) > -0.5)
        return sosfilt(butter(8, 3800, fs=sr, output="sos"), x + 0.01 * rng.standard_normal(len(t))) * 0.1

    t1 = np.arange(int(0.6 * sr)) / sr
    y = np.concatenate([0.1 * rng.standard_normal(int(5 * sr)),      # 앞 로고(전대역 잡음)
                        call(8), 0.3 * np.sin(2 * np.pi * 1000 * t1),  # 삐
                        call(6), 0.1 * rng.standard_normal(2 * sr),    # 안내(전대역)
                        call(3)]).astype(np.float32)                    # 4초 미만 → 버림
    ch = bench_make.call_chunks(y, sr)
    assert len(ch) == 2, ch
    (a0, a1), (b0, b1) = ch
    assert 4.9 < a0 < 5.6 and 12.4 < a1 <= 13.1, ch
    assert 13.6 <= b0 < 14.2 and 18.9 < b1 < 19.7, ch


def test_end_to_end_mock():
    import soundfile as sf
    root = tempfile.mkdtemp()
    rows = []
    for i in range(4):
        for lab, sig in (("real", _speech(5, i)), ("fake", _artifact(5, 10 + i))):
            p = os.path.join(root, "audio", f"{lab}{i}.wav")
            os.makedirs(os.path.dirname(p), exist_ok=True)
            sf.write(p, sig, SR)
            rows.append(bench_make._row(id=f"{lab}{i}", path=f"audio/{lab}{i}.wav", source="t", voice_label=lab,
                                        content_label="phishing" if i % 2 else "normal",
                                        generator="tone" if lab == "fake" else "", duration="5"))
    man = os.path.join(root, "manifest.csv")
    bench_ko.write_manifest(man, rows)
    common = ["--root", root]
    bench_make.main(common + ["partial", "--n", "3", "--seg-min", "1.0", "--seg-max", "1.5"])
    bench_make.main(common + ["channel", "--codecs", "g711", "--voice", "real,fake"])
    bench_make.main(common + ["modify", "--mods", "pitch+4", "--source", "t", "--limit", "2"])
    extra = bench_make._row(id="unv0", path="audio/real0.wav", source="fss", voice_label="unverified",
                            content_label="phishing", channel="phone_youtube", note="2026")
    bench_ko.write_manifest(man, [extra], append=True)
    m = bench_ko.read_manifest(man)
    assert sum(r["voice_label"] == "modified" for r in m) == 2
    assert sum(r["voice_label"] == "partial" for r in m) == 3
    assert sum(r["channel"] == "g711" for r in m) == 8
    scores, xai = os.path.join(root, "s.csv"), os.path.join(root, "x.csv")
    bench_ko.main(["eval", "--manifest", man, "--out", scores, "--limit", "5"])
    bench_ko.main(["eval", "--manifest", man, "--out", scores])  # 이어서
    s = bench_ko._read(scores)
    assert len(s) == len(m) and len({r["id"] for r in s}) == len(m)
    clean = [r for r in s if r["channel"] == "clean"]
    _, tab = bench_ko.detection_table(clean)
    assert tab["clean"]["eer_fake"] == 0.0
    bench_ko.main(["xai", "--manifest", man, "--out", xai])
    x = bench_ko._read(xai)
    assert len(x) == 3
    # mock 은 5 kHz 톤을 근거로 보므로 끼워 넣은 구간을 짚어야 한다
    assert np.mean([float(r["hit_top1"]) for r in x]) >= 2 / 3
    bench_ko.main(["report", "--scores", scores, "--xai", xai, "--manifest", man])
    assert bench_ko.unverified_table([dict(r, note="2026") for r in s if r["voice_label"] == "unverified"])
    assert bench_ko.modified_table(s)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
