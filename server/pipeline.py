import logging
import time

import numpy as np

from . import attribution, config, explainer, forensics, transcribe
from .audio_io import load_audio, resample
from .detector import get_detector
from .spectral import display_spectrogram

log = logging.getLogger("pipeline")


class AnalysisError(ValueError):
    pass


# 진행 단계 (화면 표시용). progress(stage, label, frac) — frac 은 단계 안 진행률(0–1) 또는 None
STAGES = {
    "detector": "탐지 모델 추론",
    "attribution": "시간×주파수 가리기 분석",
    "forensics": "음향 단서 측정",
    "asr": "받아쓰기 (Whisper)",
    "explain": "설명 생성",
}


def _logit(p):
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def partial_check(p_windows, spans, p_overall):
    """'일부 구간 합성 의심' 판정. 창 평균(전체 판정)은 짧은 합성 구간을 묻어 버리므로 따로 본다.
    최대 창이 fake 쪽이고, 그 창 logit 이 창 logit 중앙값보다 PARTIAL_MIN_CONTRAST 이상 높을 때만 인정
    (코덱 잡음처럼 전체가 고르게 오른 경우를 거름). 전체 판정이 이미 '합성 의심 높음'이면 적용하지 않음."""
    p = np.asarray(p_windows, dtype=np.float64)
    L = _logit(p)
    k = int(np.argmax(p))
    contrast = float(L[k] - np.median(L))
    suspected = bool(len(p) >= 2 and p_overall < 0.7 and p[k] >= config.PARTIAL_MIN_PFAKE
                     and contrast >= config.PARTIAL_MIN_CONTRAST)
    a, b = spans[k]
    return {"suspected": suspected, "window": [round(float(a), 2), round(float(b), 2)],
            "p_fake": round(float(p[k]), 4), "median_p_fake": round(float(np.median(p)), 4),
            "contrast": round(contrast, 2),
            "min_contrast": config.PARTIAL_MIN_CONTRAST if np.isfinite(config.PARTIAL_MIN_CONTRAST) else None,
            "min_p_fake": config.PARTIAL_MIN_PFAKE}


def analyze_array(y, sr, filename="", transcript_override=None, progress=None):
    def report(stage, frac=None):
        if progress:
            try:
                label = STAGES[stage]
                if stage == "explain":
                    label += " (GPT)" if config.EXPLAINER == "openai" else ""
                progress(stage, label, frac)
            except Exception:  # 진행 보고 실패가 분석을 막지 않게
                log.debug("progress callback 실패", exc_info=True)

    timings = {}
    t = time.time()
    y = y[: int(config.MAX_SECONDS * sr)]
    if len(y) / sr < config.MIN_SECONDS:
        raise AnalysisError(f"음성이 너무 짧습니다 (최소 {config.MIN_SECONDS}초)")
    if np.max(np.abs(y)) < 1e-4:
        raise AnalysisError("신호가 거의 무음입니다")
    y16 = resample(y, sr, config.MODEL_SR)
    report("detector")
    det = get_detector()
    # 탐지·occlusion 용 파형 (AntiDeepfake: 파일 전체 layer_norm). 스펙트로그램·음향 단서·ASR 은 원본 y16
    y_det = det.prepare(y16)

    # 전체 점수 = 창별 점수의 평균 (탐지기가 약 4초 고정 입력이라 파일 전체를 한 번에 못 봄)
    crops, spans = attribution.local_windows(y_det, det)
    pm = det.predict_per_model(crops)
    per_model = {k: float(np.mean(v)) for k, v in pm.items()}
    p_windows = np.mean(np.stack(list(pm.values())), axis=0)
    p_overall = float(np.mean(p_windows))
    p_max = float(np.max(p_windows))
    curve = attribution.build_curve(spans, p_windows)
    partial = partial_check(p_windows, spans, p_overall)
    timings["detector"] = time.time() - t

    t = time.time()
    report("attribution", 0.0)
    occ = attribution.occlusion_map(y_det, det, progress=lambda d, n: report("attribution", d / n))
    regions = attribution.top_regions(occ, k=config.TOP_REGIONS)
    # 모든 창이 실제 쪽이면 '의심 영역'은 근거가 아니라 상대적으로 덜 실제 같은 곳일 뿐 → 표시하지 않음.
    # 부분 합성(평균은 낮고 한 창만 높음)을 놓치지 않도록 평균이 아니라 최대 창 기준.
    occ["regions_min_p_fake"] = config.REGION_MIN_PFAKE
    occ["regions_peak_min_delta"] = config.REGION_PEAK_MIN_DELTA
    occ["regions_local_peak"] = False
    occ["regions_suppressed"] = bool(regions) and p_max < config.REGION_MIN_PFAKE
    if occ["regions_suppressed"]:
        # 예외: 한 시간 칸만 강하게 튀면(부분 합성에서 흔함) 그 칸과 겹치는 영역만 약한 근거로 남긴다
        ti = np.asarray(occ.get("time_importance") or [0.0], dtype=float)
        k = int(np.argmax(ti))
        if occ.get("score") == "logit" and ti[k] >= config.REGION_PEAK_MIN_DELTA:
            a, b = occ["time_edges"][k]
            regions = [r for r in regions if r["t_start"] < b and r["t_end"] > a]
            for i, r in enumerate(regions):
                r["id"] = f"R{i + 1}"
            if regions:
                occ.update(regions_suppressed=False, regions_local_peak=True,
                           peak_time=[round(float(a), 2), round(float(b), 2)], peak_delta=round(float(ti[k]), 3))
        if occ["regions_suppressed"]:
            regions = []
    timings["attribution"] = time.time() - t

    t = time.time()
    report("forensics")
    fx = forensics.Forensics(y, sr, y16)
    cues = fx.cues()
    tracks = fx.tracks()
    # 시간 셀별 말소리 비율 → 설명에서 "모델 근거가 말소리/쉼 어디에 있나" 해석
    occ["speech_ratio"] = [fx.speech_ratio(a, b) for a, b in occ["time_edges"]]
    timings["forensics"] = time.time() - t

    t = time.time()
    if transcript_override is None and config.ASR_ENABLED:
        report("asr")
    tr = transcript_override if transcript_override is not None else transcribe.transcribe(y16)
    timings["asr"] = time.time() - t
    words = tr["words"] if tr else []
    for r in regions:
        r["words"] = transcribe.words_in(words, r["t_start"], r["t_end"])
        r["local"] = fx.local(r["t_start"], r["t_end"])

    result = {
        "meta": {"filename": filename, "sr": sr, "duration": len(y) / sr,
                 "truncated_to": config.MAX_SECONDS, "model_sr": config.MODEL_SR},
        "overall": {"p_fake": p_overall, "p_fake_max_window": p_max, "n_windows": len(crops),
                    "aggregation": "창 평균", "per_model": per_model, "partial": partial,
                    "verdict": explainer.verdict_label(p_overall, partial), "detectors": det.info()},
        "spectrogram": display_spectrogram(y, sr),
        "local_curve": curve,
        "occlusion": occ,
        "regions": regions,
        "band_summary": attribution.band_summary(occ),
        "cues": cues,
        "tracks": tracks,
        "transcript": tr,
    }
    t = time.time()
    report("explain")
    result["explanation"] = explainer.explain(result)
    timings["explain"] = time.time() - t
    result["meta"]["timings_sec"] = {k: round(v, 2) for k, v in timings.items()}
    return result


def analyze_bytes(data, filename="", progress=None):
    try:
        y, sr = load_audio(data, filename)
    except Exception as e:
        raise AnalysisError(f"오디오를 읽을 수 없습니다: {e}") from e
    return analyze_array(y, sr, filename, progress=progress)
