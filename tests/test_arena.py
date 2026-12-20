"""ONNX 탐지기 통합부 테스트 (onnxruntime·네트워크 없이).
- 점수 변환, pad_fixed(0 패딩·반복), layer_norm
- 고정 길이(64,600) 모델에서 occlusion 컨텍스트 길이와 짧은 음성 마스킹(반복이면 모든 반복본, 0 패딩이면 원래 구간)
- 파이프라인이 prepare()(정규화) 파형을 탐지기에 넣는지
- OnnxDetector: 가짜 onnxruntime 세션으로 입력 길이·dtype·출력(bona fide log-softmax) 해석 검증
"""
import os
import sys
import tempfile
import types

os.environ.setdefault("DETECTOR_BACKEND", "mock")
os.environ.setdefault("ASR", "off")
os.environ.setdefault("EXPLAINER", "template")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402

from server import attribution, config, detector  # noqa: E402
from server.audio_io import load_audio, resample  # noqa: E402
from tools.make_demo_audio import make  # noqa: E402

L = 64600


def test_score_conversion():
    logp_bona = np.log(np.array([0.9, 0.5, 0.01]))
    np.testing.assert_allclose(detector.bonafide_score_to_pfake(logp_bona), [0.1, 0.5, 0.99], atol=1e-9)
    np.testing.assert_allclose(detector.bonafide_score_to_pfake([0.8]), [0.2], atol=1e-9)


def test_pad_fixed():
    w = np.arange(10, dtype=np.float32)
    assert len(detector.pad_fixed(w, 25, "tile")) == 25 and detector.pad_fixed(w, 25, "tile")[12] == 2
    z = detector.pad_fixed(w, 25, "zero")
    assert len(z) == 25 and np.array_equal(z[:10], w) and not z[10:].any()
    assert config.DETECTOR_PAD == "zero" and not detector.pad_fixed(w, 25)[10:].any()  # 기본은 0 패딩
    assert np.array_equal(detector.pad_fixed(np.arange(100.0), 30), np.arange(30.0))


def test_layer_norm():
    y = np.random.default_rng(0).normal(0.3, 0.2, 16000).astype(np.float32)
    n = detector.layer_norm(y)
    assert n.dtype == np.float32 and abs(n.mean()) < 1e-5 and abs(n.std() - 1) < 1e-3
    np.testing.assert_allclose(detector.layer_norm(y * 7), n, atol=1e-3)   # 음량과 무관 (eps 영향만)


class RecordingMock(detector.MockDetector):
    def __init__(self):
        super().__init__(fixed_len=L)
        self.lengths = set()

    def predict(self, wavs):
        self.lengths.update(len(w) for w in wavs)
        return super().predict(wavs)


def _demo16():
    p = make(os.path.join(tempfile.mkdtemp(), "d.wav"))
    y, sr = load_audio(open(p, "rb").read())
    return resample(y, sr, 16000)


def test_fixed_len_contexts_and_regions():
    y16 = _demo16()
    det = RecordingMock()
    occ = attribution.occlusion_map(y16, det)
    assert det.lengths == {L}, det.lengths          # 모든 입력이 정확히 64,600 샘플
    assert occ["context_sec"] == round(L / 16000, 3) and not occ["tiled_short_input"]
    top = attribution.top_regions(occ)[0]
    assert top["t_start"] >= 3.0 and top["f_lo"] == 4500, top


def test_short_input_masks_every_copy():
    y16 = _demo16()[int(3.6 * 16000):int(5.6 * 16000)]  # 2 s, 합성 구간만 → 모델은 반복 입력을 봄
    old = config.DETECTOR_PAD
    try:
        config.DETECTOR_PAD = "tile"
        _, intervals = attribution._crop_for_cell(y16, 0.5, 1.0, L, 16000)
        assert intervals == [(0.5, 1.0), (2.5, 3.0), (4.5, 5.0)]
        occ = attribution.occlusion_map(y16, detector.MockDetector(fixed_len=L))
        assert occ["tiled_short_input"] and occ["pad_mode"] == "tile"
        assert np.asarray(occ["matrix"])[6].max() > 0  # 4.5–6 kHz 대역이 근거로 잡혀야 함
    finally:
        config.DETECTOR_PAD = old


def test_short_input_zero_pad_masks_only_original():
    y16 = _demo16()[int(3.6 * 16000):int(5.6 * 16000)]
    crop, intervals = attribution._crop_for_cell(y16, 0.5, 1.0, L, 16000)
    assert intervals == [(0.5, 1.0)] and len(crop) == L and not crop[len(y16):].any()
    occ = attribution.occlusion_map(y16, detector.MockDetector(fixed_len=L))
    assert not occ["tiled_short_input"] and occ["padded_short_input"] and occ["pad_mode"] == "zero"
    assert np.asarray(occ["matrix"])[6].max() > 0


def test_pipeline_feeds_prepared_waveform_to_detector():
    """탐지 창·occlusion 입력은 prepare() 결과, 스펙트로그램·음향 단서는 원본."""
    from server import pipeline
    y16 = _demo16()

    class ScaledMock(detector.MockDetector):  # prepare 가 1000배 → 탐지기 입력은 모두 |x|>1 이어야 함
        input_norm = "layer_norm"

        def prepare(self, y):
            return np.asarray(y, np.float32) * 1000

        def predict_per_model(self, wavs):
            assert all(np.abs(w).max() > 1 for w in wavs), "원본 파형이 탐지기에 들어감"
            return super().predict_per_model(wavs)

    old = detector._detector
    try:
        detector._detector = ScaledMock(fixed_len=L)
        r = pipeline.analyze_array(y16, 16000)
        assert r["occlusion"]["input_norm"] == "layer_norm"
        assert r["regions"] and r["regions"][0]["f_lo"] == 4500
    finally:
        detector._detector = old


class SaturatedMock(detector.MockDetector):
    """실제 탐지기처럼 TTS 에서 P(fake)≈1−1e-6 으로 포화되는 탐지기."""

    def predict_per_model(self, wavs):
        base = np.array([self._score(w) for w in wavs])
        logit = 10.0 + 5.0 * base  # 4.5–6 kHz 피크가 있으면 logit 15, 가리면 10 쪽으로
        return {self.names[0]: 1.0 / (1.0 + np.exp(-logit))}


def test_saturated_detector_still_gives_regions():
    y16 = _demo16()
    old = config.OCCLUSION_SCORE
    try:
        config.OCCLUSION_SCORE = "prob"
        occ_p = attribution.occlusion_map(y16, SaturatedMock(fixed_len=L))
        assert attribution.top_regions(occ_p) == []          # Δp 는 1e-5 수준이라 사라짐 (기존 문제)
        config.OCCLUSION_SCORE = "logit"
        occ = attribution.occlusion_map(y16, SaturatedMock(fixed_len=L))
        assert occ["score"] == "logit" and occ["score_label"] == "Δlogit"
        top = attribution.top_regions(occ)
        assert top and top[0]["f_lo"] == 4500 and top[0]["delta_p_max"] > 0.05, top[:1]
    finally:
        config.OCCLUSION_SCORE = old


def test_mask_consensus():
    a = np.array([0.4, 0.3, -0.2, 0.1, 0.0])
    b = np.array([0.1, -0.2, -0.5, 0.3, 0.2])
    np.testing.assert_allclose(attribution.consensus(a, b), [0.1, 0.0, -0.2, 0.1, 0.0])
    y16 = _demo16()
    old = config.OCCLUSION_MODE
    try:
        config.OCCLUSION_MODE = "noise"
        n1 = attribution.occlusion_map(y16, detector.MockDetector(fixed_len=L))["n_forward"]
        config.OCCLUSION_MODE = "both"
        occ = attribution.occlusion_map(y16, detector.MockDetector(fixed_len=L))
        n_t = len(occ["time_edges"])
        assert occ["mode"] == "noise+zero" and occ["n_forward"] == n1 + n_t * 9
        assert 0 <= occ["mask_agreement"] <= 1
        assert attribution.top_regions(occ)[0]["f_lo"] == 4500  # 실제 아티팩트 대역은 두 방식 모두 잡아야 함
    finally:
        config.OCCLUSION_MODE = old


def test_grounding_negative_numbers_and_empty_sections():
    from server import explainer
    ev = {"extra": {"noise_floor_dbfs": -120.0}, "v": 57.9}
    assert explainer.grounding_check("무음 바닥 -120.0 dBFS, 절벽 57.9", ev)["ok"]
    assert not explainer.grounding_check("절벽 63.2", ev)["ok"]
    assert explainer.empty_sections("결론:\n모델이 본 곳:\n교차 확인:\n- x\n한계:\ny") == ["결론:", "모델이 본 곳:"]
    assert explainer.empty_sections("결론: a\n모델이 본 곳: b\n교차 확인: c\n한계: d") == []
    assert explainer.empty_sections("결론: a") == ["모델이 본 곳:", "교차 확인:", "한계:"]


def test_regions_hidden_when_every_window_is_real():
    from server import explainer, pipeline
    y16 = _demo16()

    class RealMock(detector.MockDetector):  # 전 구간 실제 쪽(P<0.25)이지만 4.5–6 kHz 피크엔 여전히 반응
        def predict_per_model(self, wavs):
            logit = -6.0 + 5.0 * np.array([self._score(w) for w in wavs])
            return {self.names[0]: 1.0 / (1.0 + np.exp(-logit))}

    old = detector._detector
    try:
        detector._detector = RealMock(fixed_len=L)
        r = pipeline.analyze_array(y16, 16000)
        assert r["overall"]["p_fake_max_window"] < 0.5
        assert r["occlusion"]["regions_suppressed"] and r["regions"] == []
        assert np.asarray(r["occlusion"]["matrix"]).max() > 0        # 히트맵은 그대로 남김
        assert "의심 영역을 표시하지 않습니다" in explainer.template_explanation(r["explanation"]["evidence"])
        assert r["explanation"]["grounding"]["ok"], r["explanation"]["grounding"]
        # 한 시간 칸만 튀면 그 칸과 겹치는 영역만 약한 근거로 남김 (기준을 낮춰 강제로 발동)
        old_peak = config.REGION_PEAK_MIN_DELTA
        try:
            config.REGION_PEAK_MIN_DELTA = 0.01
            rp = pipeline.analyze_array(y16, 16000)
        finally:
            config.REGION_PEAK_MIN_DELTA = old_peak
        occ = rp["occlusion"]
        assert occ["regions_local_peak"] and not occ["regions_suppressed"] and rp["regions"]
        a, b = occ["peak_time"]
        assert all(r["t_start"] < b and r["t_end"] > a for r in rp["regions"])
        assert [r["id"] for r in rp["regions"]] == [f"R{i + 1}" for i in range(len(rp["regions"]))]
        text = explainer.template_explanation(rp["explanation"]["evidence"])
        assert "약한 근거" in text and rp["explanation"]["grounding"]["ok"], rp["explanation"]["grounding"]
        config.REGION_PEAK_MIN_DELTA, saved = float("inf"), config.REGION_PEAK_MIN_DELTA
        try:
            assert pipeline.analyze_array(y16, 16000)["occlusion"]["regions_suppressed"]
        finally:
            config.REGION_PEAK_MIN_DELTA = saved
        detector._detector = SaturatedMock(fixed_len=L)              # 가짜 쪽이면 그대로 표시
        r2 = pipeline.analyze_array(y16, 16000)
        assert not r2["occlusion"]["regions_suppressed"] and r2["regions"]
    finally:
        detector._detector = old


def test_partial_verdict():
    """최대 창 하나만 두드러지게 fake 쪽일 때만 '일부 구간 합성 의심'. 전체가 고르게 오르면(코덱 잡음) 아님."""
    from server import explainer, pipeline
    spans = [(i * 0.5, i * 0.5 + 4.0) for i in range(9)]
    low = [0.001] * 9
    spike = list(low); spike[4] = 0.9
    pa = pipeline.partial_check(spike, spans, float(np.mean(spike)))
    assert pa["suspected"] and pa["window"] == [2.0, 6.0] and pa["contrast"] >= config.PARTIAL_MIN_CONTRAST
    flat = [0.3] * 9; flat[4] = 0.9                                   # 전체가 오른 상태에서 한 창만 조금 더
    assert not pipeline.partial_check(flat, spans, float(np.mean(flat)))["suspected"]
    assert not pipeline.partial_check(low, spans, 0.001)["suspected"]
    assert not pipeline.partial_check([0.99], [(0, 4)], 0.99)["suspected"]  # 창 하나
    assert not pipeline.partial_check([0.99] * 9, spans, 0.99)["suspected"]  # 전체 판정이 이미 합성
    assert explainer.verdict_label(0.1, pa) == "일부 구간 합성 의심"
    assert explainer.verdict_label(0.9, pa) == "합성 의심 높음"
    # 설명문에 들어가고 숫자 grounding 통과
    old = detector._detector
    try:
        detector._detector = SaturatedMock(fixed_len=L)
        r = pipeline.analyze_array(_demo16(), 16000)
    finally:
        detector._detector = old
    r["overall"]["p_fake"] = 0.1
    r["overall"]["partial"] = pa
    ev = explainer.build_evidence(r)
    assert ev["overall"]["verdict"] == "일부 구간 합성 의심"
    text = explainer.template_explanation(ev)
    assert "일부 구간만 합성됐을 가능성" in text and "2–6초" in text, text
    g = explainer.grounding_check(text, ev)
    assert g["ok"], g
    old_c = config.PARTIAL_MIN_CONTRAST
    try:
        config.PARTIAL_MIN_CONTRAST = float("inf")
        off = pipeline.partial_check(spike, spans, 0.1)
        assert not off["suspected"] and off["min_contrast"] is None
    finally:
        config.PARTIAL_MIN_CONTRAST = old_c


def test_parse_spec():
    assert detector._parse_spec("a/B:m.onnx@abc") == ("a/B", "m.onnx", "abc")
    assert detector._parse_spec("a/B:m.onnx") == ("a/B", "m.onnx", None)


def test_onnx_detector_with_fake_runtime():
    """onnxruntime 없이 OnnxDetector 의 입력 규칙·출력 해석·로컬 파일 우선 경로를 검증."""
    root = tempfile.mkdtemp()
    for name in ("Stub-SLS", "Stub-ADF"):
        os.makedirs(os.path.join(root, name))
    open(os.path.join(root, "Stub-SLS", "sls.onnx"), "wb").close()  # log-softmax 출력, 64,600
    open(os.path.join(root, "Stub-ADF", "adf.onnx"), "wb").close()  # 로짓 출력, 64,000
    seen = {}

    class _IO:
        def __init__(self, name, shape):
            self.name, self.shape = name, shape

    class FakeSession:
        def __init__(self, path, providers):
            assert os.path.exists(path) and providers[-1] == "CPUExecutionProvider"
            self.providers = providers
            self.kind = "adf" if path.endswith("adf.onnx") else "sls"
            self.L = 64000 if self.kind == "adf" else L

        def get_inputs(self):
            return [_IO("wav", ["batch", self.L])]

        def get_outputs(self):
            return [_IO("hidden", ["batch", 201, 1024]), _IO("logits", ["batch", 2])]

        def get_providers(self):
            return self.providers

        def run(self, _, feeds):
            x = feeds["wav"]
            assert x.dtype == np.float32 and x.shape[1] == self.L
            seen.setdefault(self.kind, set()).add(x.shape[1])
            # bona fide 확률: 진폭이 클수록 '가짜'라고 치는 임의 규칙
            p_bona = 1.0 / (1.0 + np.abs(x).mean(axis=1) * 10)
            if self.kind == "sls":   # log-softmax
                out = np.stack([np.log(1 - p_bona + 1e-9), np.log(p_bona)], axis=1)
            else:                    # 정규화 안 된 로짓 (+3 은 log-softmax 가 지워야 하는 공통 오프셋)
                lo = np.log(p_bona / (1 - p_bona + 1e-9))
                out = np.stack([np.zeros_like(lo) + 3, lo + 3], axis=1)
            return [np.zeros((len(x), 201, 1024), np.float32), out]

    fake_ort = types.ModuleType("onnxruntime")
    fake_ort.InferenceSession = FakeSession
    fake_ort.get_available_providers = lambda: ["CPUExecutionProvider"]
    old_dir, old_ort = config.MODELS_DIR, sys.modules.get("onnxruntime")
    config.MODELS_DIR, sys.modules["onnxruntime"] = root, fake_ort
    try:
        quiet = np.full(70000, 0.01, np.float32)  # 두 모델 길이보다 길게 (0 패딩이면 길이마다 평균이 달라짐)
        loud = np.full(100000, 0.5, np.float32)
        sls = detector.OnnxDetector(["someone/Stub-SLS:sls.onnx@deadbeef"])
        adf = detector.OnnxDetector(["someone/Stub-ADF:adf.onnx"])
        p_sls, p_adf = sls.predict([quiet, loud]), adf.predict([quiet, loud])
        assert p_sls.shape == (2,) and 0 <= p_sls[0] < p_sls[1] <= 1, p_sls
        np.testing.assert_allclose(p_adf, p_sls, atol=1e-6)   # 로짓/log-softmax 어느 쪽이든 같은 P(fake)
        assert sls.models[0]["out_idx"] == 1 and sls.fixed_len == L and adf.fixed_len == 64000
        assert sls.info()[0]["revision"] == "deadbeef"
        both = detector.OnnxDetector(["someone/Stub-SLS:sls.onnx", "someone/Stub-ADF:adf.onnx"])
        assert both.fixed_len == L                            # 컨텍스트는 가장 긴 입력 기준
        both.predict([loud])
        assert seen == {"sls": {L}, "adf": {64000}}, seen    # 각 모델은 자기 길이만 받음
        assert adf.input_norm == "none" and adf.models[0]["norm"] == "none"  # 목록에 없는 저장소는 정규화 안 함

        # 정규화: auto 는 ONNX_INPUT_NORM 의 저장소별 기본을 따름
        old_norm = dict(config.ONNX_INPUT_NORM)
        config.ONNX_INPUT_NORM["someone/Stub-ADF"] = "layer_norm"
        try:
            adf_n = detector.OnnxDetector(["someone/Stub-ADF:adf.onnx"])
            assert adf_n.input_norm == "layer_norm" and adf_n.info()[0]["input_norm"] == "layer_norm"
            noise = np.random.default_rng(1).normal(0, 0.2, 30000).astype(np.float32)
            prep = adf_n.prepare(noise)
            assert abs(prep.std() - 1) < 1e-3
            mixed = detector.OnnxDetector(["someone/Stub-SLS:sls.onnx", "someone/Stub-ADF:adf.onnx"])
            assert mixed.input_norm == "per_input"                     # 서로 다르면 모델별로 입력마다
            np.testing.assert_allclose(mixed.prepare(noise), noise)    # 파이프라인은 원본을 넘김
            got = {}
            orig = mixed.models[1]["sess"].run

            def spy(names, feeds):
                got["adf_std"] = float(feeds["wav"][0, :30000].std())
                return orig(names, feeds)
            mixed.models[1]["sess"].run = spy
            mixed.predict([noise])
            assert abs(got["adf_std"] - 1) < 1e-3, got                # ADF 만 정규화된 입력을 받음
        finally:
            config.ONNX_INPUT_NORM.clear()
            config.ONNX_INPUT_NORM.update(old_norm)
    finally:
        config.MODELS_DIR = old_dir
        if old_ort is None:
            sys.modules.pop("onnxruntime", None)
        else:
            sys.modules["onnxruntime"] = old_ort


def test_openai_explainer_and_fallback():
    import io, json as _json, urllib.request
    from server import config, explainer
    ev = {"overall": {"p_fake": 0.97}}
    sent = {}

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake_urlopen(req, timeout=0):
        sent["auth"] = req.headers.get("Authorization")
        sent["body"] = _json.loads(req.data)
        return Resp(_json.dumps({"model": "m", "choices": [{"message": {"content": "결론: 97%"}}]}).encode())

    old = (config.OPENAI_API_KEY, urllib.request.urlopen)
    try:
        config.OPENAI_API_KEY, urllib.request.urlopen = "sk-test", fake_urlopen
        text, model = explainer._openai(ev)
        assert text == "결론: 97%" and model == "m" and sent["auth"] == "Bearer sk-test"
        assert "EVIDENCE" in sent["body"]["messages"][1]["content"]
        config.OPENAI_API_KEY = None                      # 키 없으면 예외 → explain() 이 template 로 대체
        try:
            explainer._openai(ev)
            assert False
        except RuntimeError:
            pass
    finally:
        config.OPENAI_API_KEY, urllib.request.urlopen = old


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
