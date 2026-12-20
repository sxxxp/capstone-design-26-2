"""환경변수 기반 설정. 추론 파이프라인용."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _env(key, default=None):
    v = os.environ.get(key)
    return default if v is None or v == "" else v


# ── 탐지 모델
#   onnx : Arena ONNX 탐지기 (기본) — onnxruntime 으로 추론
#   hf   : transformers audio-classification 체크포인트 (팀 WavLM 등)
#   mock : UI 개발용 휴리스틱
DETECTOR_BACKEND = _env("DETECTOR_BACKEND", "onnx")
# "repo:파일.onnx[@revision]" 를 콤마로 여러 개 → 평균 앙상블. 기본값은 커밋 고정.
#   기본 MMS-300M-AntiDeepfake-NDA: 다국어 사후학습, Arena In-the-Wild EER 3.77%, 입력 64,000. CC BY-NC-SA 4.0(비상업)
#   이전 기본 XLSR-SLS: 영어(ASVspoof 2019 LA) 학습, In-the-Wild 7.46%, 입력 64,600. 실제 노래를 97% 가짜로 오판
ONNX_PRESETS = {
    "antideepfake": "SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake-NDA:mms-300m-antideepfake-nda.onnx"
                    "@b6796049842b0184983fa628589f1068b79ca92a",
    "xlsr-sls": "SpeechAntiSpoofingBenchmarks/XLSR-SLS:xlsr-sls.onnx@6b99ebc9d9240571c4fe21b364d49845ce9b6bd9",
}
ONNX_MODELS = [ONNX_PRESETS.get(m.strip(), m.strip()) for m in _env(
    "ONNX_MODELS", "antideepfake").split(",") if m.strip()]
# ONNX 입력 길이가 동적일 때만 쓰는 예비값 (고정이면 ONNX shape 를 따름)
DETECTOR_FIXED_LEN = int(_env("DETECTOR_FIXED_LEN", "64000"))
# 탐지기 입력 정규화: auto(저장소별 기본, ONNX_INPUT_NORM) | layer_norm(파일 전체 평균 0·분산 1) | none
#   AntiDeepfake 원본 평가 코드는 파형 전체를 layer_norm 해서 넣는데 Arena ONNX 그래프엔 이 단계가 없다.
#   실측(In-the-Wild 3,702개, tools/eval_detector.py, 0 패딩):
#     AntiDeepfake 정규화 없음 7.80% → layer_norm 2.32% (원본 PyTorch·전체 길이 2.40%)
#     XLSR-SLS    정규화 없음 10.02% → layer_norm 3.62% (원본 코드 확인은 못 함, 실측으로 결정)
DETECTOR_INPUT_NORM = _env("DETECTOR_INPUT_NORM", "auto")
ONNX_INPUT_NORM = {
    "SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake-NDA": "layer_norm",
    "SpeechAntiSpoofingBenchmarks/XLSR-SLS": "layer_norm",
}
# 고정 길이보다 짧은 입력 채우기: zero(뒤에 0, 기본) | tile(반복, Arena 모델 카드 규칙)
#   실측(AntiDeepfake + layer_norm): zero 2.32% · tile 4.13% (2 s 미만 7.11% · 11.59%)
DETECTOR_PAD = _env("DETECTOR_PAD", "zero")
MODELS_DIR = _env("MODELS_DIR", os.path.join(ROOT, "models"))

DETECTOR_MODELS = [m.strip() for m in _env("DETECTOR_MODELS", "").split(",") if m.strip()]  # hf 백엔드용
FAKE_LABEL_INDEX = _env("FAKE_LABEL_INDEX")

# ── 음성 인식 (단어 타임스탬프 → 의심 구간에 단어 붙이기)
ASR_ENABLED = _env("ASR", "on").lower() != "off"
ASR_MODEL = _env("ASR_MODEL", "openai/whisper-large-v3-turbo")
# auto: Whisper 언어 자동 감지. 다른 언어를 korean 으로 강제하면 단어 시각 정렬이 깨짐
# (실측: 일본어 노래 20 s 가 단어 1개로 뭉침 → auto 에서는 5개 구절)
ASR_LANGUAGE = _env("ASR_LANGUAGE", "auto")

# ── 설명 생성 LLM: auto = local(EXAONE) → 실패 시 template
# template(기본): 규칙 기반 — 수치·판정 방향이 항상 맞고 즉시 생성.
# local(EXAONE 1.2B)은 기준 방향을 거꾸로 서술하는 등 논리 오류가 있어 선택 사항으로만 둠
# openai: OPENAI_API_KEY 가 있으면 기본. 실패하면 template 로 대체
OPENAI_API_KEY = _env("OPENAI_API_KEY")
OPENAI_MODEL = _env("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_BASE_URL = _env("OPENAI_BASE_URL", "https://api.openai.com/v1")
EXPLAINER = _env("EXPLAINER", "openai" if OPENAI_API_KEY else "template")  # openai | template | local | api | auto(=local→template)
EXPLAINER_LOCAL_MODEL = _env("EXPLAINER_LOCAL_MODEL", "LGAI-EXAONE/EXAONE-4.0-1.2B")
EXPLAINER_API_MODEL = _env("EXPLAINER_API_MODEL", "Qwen/Qwen2.5-7B-Instruct")
HF_TOKEN = _env("HF_TOKEN")

DEVICE = _env("DEVICE", "auto")  # auto | cpu | cuda
# 모델별 장치 (기본은 DEVICE). VRAM 이 작으면 EXPLAINER_DEVICE=cpu 처럼 일부만 CPU 로
ASR_DEVICE = _env("ASR_DEVICE", DEVICE)
EXPLAINER_DEVICE = _env("EXPLAINER_DEVICE", DEVICE)

# ── 분석 파라미터
MODEL_SR = 16000
MAX_SECONDS = float(_env("MAX_SECONDS", "20"))
MIN_SECONDS = 1.0
TIME_CELL = float(_env("TIME_CELL", "0.5"))        # occlusion 시간 셀 (초)
CONTEXT_SEC = float(_env("CONTEXT_SEC", "4.0"))    # 가변 길이 모델(hf)의 셀 주변 입력 길이
LOCAL_WIN = float(_env("LOCAL_WIN", "2.0"))        # 가변 길이 모델의 구간별 창 (고정 길이 모델은 그 길이 사용)
LOCAL_HOP = float(_env("LOCAL_HOP", "0.5"))
# both: 잡음·무음 두 방식으로 가리고 부호가 일치하는 기여만 인정 (forward 2배, 기본)
# 실측: TTS 2개에서 두 방식 상관 0.38–0.47 → 한 방식만 쓰면 마스킹 아티팩트가 근거로 섞임
OCCLUSION_MODE = _env("OCCLUSION_MODE", "both")    # both | noise | zero
# 기여도 단위. logit: Δ log-odds (P≈1 로 포화돼도 차이가 보임, 기본) · prob: Δp
OCCLUSION_SCORE = _env("OCCLUSION_SCORE", "logit")
BATCH_SIZE = int(_env("BATCH_SIZE", "8"))   # 6 GB GPU 기준 (16은 VRAM 넘쳐 오히려 느림)
TOP_REGIONS = int(_env("TOP_REGIONS", "5"))
# 최대 창 P(fake) 가 이보다 낮으면(전 구간 실제 쪽) 의심 영역 R1..Rk 를 표시하지 않음. 히트맵은 그대로
REGION_MIN_PFAKE = float(_env("REGION_MIN_PFAKE", "0.5"))
# 위 규칙의 예외: 시간 칸 하나를 가렸을 때 Δlogit 이 이 값 이상이면(한 구간만 튐) 그 칸과 겹치는 영역만
# '약한 근거(부분 합성 가능성)'로 표시. 한국어 벤치마크 실측: 놓친 부분 합성의 22%를 되살리고 진짜 음성 오표시 1.9%
# (tools/bench_ko xai --pmax-below 0.5). logit 단위에서만 적용. 끄려면 inf
REGION_PEAK_MIN_DELTA = float(_env("REGION_PEAK_MIN_DELTA", "1.5"))
# '일부 구간 합성 의심' 판정 (전체 판정 = 창 평균과 별개). 최대 창 P(fake) ≥ PARTIAL_MIN_PFAKE 이고
# 그 창의 logit 이 전체 창 logit 중앙값보다 PARTIAL_MIN_CONTRAST 이상 높을 때(한 곳만 튐).
# 최대 창만 보면 Opus 코덱 음성에서 진짜 오판이 27–39% → 튀는 정도로 거름. 한국어 벤치마크(화자 절반 보정, 절반 검증):
# 부분 합성 놓침 원본 82.5→30%, G.711 80→37.5%, Opus 63→14.5%. 추가 오판 원본 0.3%p, G.711 2.6%p, Opus 2.8–4.9%p.
# 끄려면 PARTIAL_MIN_CONTRAST=inf
PARTIAL_MIN_PFAKE = float(_env("PARTIAL_MIN_PFAKE", "0.5"))
PARTIAL_MIN_CONTRAST = float(_env("PARTIAL_MIN_CONTRAST", "5.0"))

# 모델 입력(16 kHz) 기준 주파수 대역 경계 (Hz)
BAND_EDGES = [0, 300, 700, 1200, 2000, 3000, 4500, 6000, 8000]
BAND_MEANING = {
    (0, 300): "기본주파수(F0)·저역 험",
    (300, 700): "제1포먼트(F1) 하단",
    (700, 1200): "F1–F2 포먼트",
    (1200, 2000): "F2 포먼트",
    (2000, 3000): "F2–F3, 명료도 대역",
    (3000, 4500): "F3–F4, 음색·화자 특성",
    (4500, 6000): "고역: 마찰음·보코더 아티팩트가 드러나기 쉬움",
    (6000, 8000): "최고역: 숨소리·노이즈·대역 제한 흔적",
}

# 음향 단서 휴리스틱 임계값 — tools/calibrate.py 로 reference_stats.json 을 만들면 그걸 우선 사용
REFERENCE_STATS = _env("REFERENCE_STATS", os.path.join(ROOT, "server", "reference_stats.json"))
HEURISTICS = {
    "f0_micro_var_pct_low": 0.35,
    "f0_range_st_low": 3.0,
    "digital_silence_ratio_high": 0.3,
    "bw_cliff_db_per_khz": 25.0,
    "bw_jump_khz": 3.0,
}
