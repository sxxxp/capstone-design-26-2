"""탐지 모델 래퍼. predict(list[np.ndarray@16k]) → np.ndarray[P(fake)].

fixed_len 속성이 있으면 그 길이(샘플)만 입력받는 모델이다. attribution/pipeline 이
창·컨텍스트를 그 길이에 맞춰 만든다.
"""
import contextlib
import logging
import os
import re

import numpy as np

from . import config
from .spectral import stft

log = logging.getLogger("detector")


# ───────────────────────────── 공통 유틸 ─────────────────────────────
def pad_fixed(w, L, mode=None):
    """앞에서 L 샘플. 짧으면 mode(기본 config.DETECTOR_PAD)로 채움.
    zero: 뒤에 0 · tile: 반복 (Arena 모델 카드 규칙)."""
    w = np.asarray(w, dtype=np.float32)
    if len(w) >= L:
        return w[:L]
    if (mode or config.DETECTOR_PAD) == "tile":
        reps = int(np.ceil(L / max(1, len(w))))
        return np.tile(w, reps)[:L]
    return np.pad(w, (0, L - len(w)))


def layer_norm(y, eps=1e-5):
    """파형 전체를 평균 0·분산 1로 (torch.nn.functional.layer_norm(wav, wav.shape) 와 같음)."""
    y = np.asarray(y, dtype=np.float64)
    return ((y - y.mean()) / np.sqrt(y.var() + eps)).astype(np.float32)


def bonafide_score_to_pfake(s):
    """bona fide 클래스의 log-softmax(클수록 실제) → P(fake)."""
    s = np.asarray(s, dtype=np.float64)
    if np.all(s <= 1e-6):            # log-prob (문서화된 형식)
        p_bona = np.exp(s)
    elif np.all((s >= 0) & (s <= 1)):  # 확률로 나오는 경우
        p_bona = s
    else:                            # 로짓 등 예상 밖 → 시그모이드, 경고
        log.warning("예상 밖 점수 범위(%.3f..%.3f) — 시그모이드로 변환", s.min(), s.max())
        p_bona = 1.0 / (1.0 + np.exp(-s))
    return np.clip(1.0 - p_bona, 0.0, 1.0)


def _device():
    import torch
    if config.DEVICE != "auto":
        return config.DEVICE
    return "cuda" if torch.cuda.is_available() else "cpu"


# ───────────────────────────── ONNX (AntiDeepfake · XLSR-SLS) ─────────────────────────────
def onnx_model_dir(repo):
    return os.path.join(config.MODELS_DIR, repo.split("/")[-1])


def _parse_spec(spec):
    """"repo:파일.onnx[@revision]" → (repo, filename, revision)."""
    rev = None
    if "@" in spec:
        spec, rev = spec.rsplit("@", 1)
    repo, filename = spec.split(":")
    return repo, filename, rev


def ensure_onnx_file(repo, filename, revision=None):
    """models/<이름>/<파일> 에 ONNX 를 준비. 이미 있으면 네트워크 접근 없이 그대로 사용."""
    d = onnx_model_dir(repo)
    path = os.path.join(d, filename)
    if not os.path.exists(path):
        from huggingface_hub import hf_hub_download
        log.info("ONNX 다운로드 %s/%s@%s → %s", repo, filename, revision or "main", d)
        path = hf_hub_download(repo, filename, revision=revision, local_dir=d, token=config.HF_TOKEN)
    return path


def _onnx_providers(ort):
    want_cuda = config.DEVICE in ("auto", "cuda")
    if want_cuda and hasattr(ort, "preload_dlls"):
        # pip 로 설치한 nvidia-* CUDA/cuDNN 라이브러리를 onnxruntime 이 찾도록 미리 로드
        with contextlib.suppress(Exception):
            ort.preload_dlls()
    if want_cuda and "CUDAExecutionProvider" in ort.get_available_providers():
        # 기본 arena 는 2배씩 키워 VRAM 을 과하게 잡음 → 요청한 만큼만 (Whisper·EXAONE 과 GPU 공유)
        return [("CUDAExecutionProvider", {"arena_extend_strategy": "kSameAsRequested"}),
                "CPUExecutionProvider"]
    if config.DEVICE == "cuda":
        log.warning("CUDAExecutionProvider 를 쓸 수 없어 CPU 로 실행합니다")
    return ["CPUExecutionProvider"]


def log_softmax2(z):
    """(B, 2) 로짓 또는 log-softmax → log-softmax. 이미 log-softmax 면 그대로(멱등)."""
    z = np.asarray(z, dtype=np.float64)
    m = z.max(axis=1, keepdims=True)
    return z - (m + np.log(np.exp(z - m).sum(axis=1, keepdims=True)))


class OnnxDetector:
    """ONNX 로 내보낸 고정 길이 탐지 모델 (Arena 가 공식 체크포인트를 내보낸 것).
    입력 (B, L) float32 @16 kHz — L 은 ONNX 입력 shape 에서 읽음 (AntiDeepfake 64,000 · XLSR-SLS 64,600).
    출력 (B, 2), index 1 = bona fide. 로짓(AntiDeepfake)이든 log-softmax(XLSR-SLS)든 log-softmax 로 맞춘다.
    저장소 코드를 실행하지 않고 가중치 그래프만 읽는다."""

    def __init__(self, specs):
        import onnxruntime as ort
        providers = _onnx_providers(ort)
        self.models = []
        for spec in specs:
            repo, filename, rev = _parse_spec(spec)
            path = ensure_onnx_file(repo, filename, rev)
            sess = ort.InferenceSession(path, providers=providers)
            inp = sess.get_inputs()[0]
            dim = inp.shape[-1] if inp.shape else None
            L = dim if isinstance(dim, int) and dim > 0 else config.DETECTOR_FIXED_LEN
            out_idx = next((i for i, o in enumerate(sess.get_outputs())
                            if len(o.shape) == 2 and o.shape[-1] == 2), 0)
            norm = config.DETECTOR_INPUT_NORM
            if norm == "auto":
                norm = config.ONNX_INPUT_NORM.get(repo, "none")
            self.models.append({"name": repo, "sess": sess, "input": inp.name, "out_idx": out_idx,
                                "fixed_len": L, "provider": sess.get_providers()[0], "revision": rev,
                                "norm": norm})
            log.info("loaded %s (%s, %s, %d samples, norm=%s)", repo, filename, sess.get_providers()[0], L, norm)
        # 창·occlusion 컨텍스트는 가장 긴 입력 기준. 더 짧은 모델은 그 앞부분(pad_fixed)만 본다.
        self.fixed_len = max(m["fixed_len"] for m in self.models)
        # 모든 모델의 정규화가 같으면 파이프라인이 파일 전체에 한 번(prepare) 적용.
        # 앙상블에서 서로 다르면 per_input: 각 입력을 모델별로 정규화(파일 전체 기준과 약간 다름)
        norms = {m["norm"] for m in self.models}
        self.input_norm = norms.pop() if len(norms) == 1 else "per_input"

    def prepare(self, y16):
        """탐지기에 넣을 파형. 창 자르기·occlusion 은 이 파형 위에서 한다."""
        return layer_norm(y16) if self.input_norm == "layer_norm" else np.asarray(y16, dtype=np.float32)

    @property
    def names(self):
        return [m["name"] for m in self.models]

    def info(self):
        return [{"name": m["name"], "revision": m["revision"], "provider": m["provider"],
                 "fixed_len": m["fixed_len"], "input_norm": m["norm"],
                 "input": f"{m['fixed_len']} samples @16 kHz "
                          f"(짧으면 {'반복' if config.DETECTOR_PAD == 'tile' else '0 패딩'}, 길면 앞부분)",
                 "score": "index 1 = bona fide, log-softmax → P(fake)=1−exp(score)"} for m in self.models]

    def _prep(self, m, w):
        if self.input_norm == "per_input" and m["norm"] == "layer_norm":
            w = layer_norm(w)
        return pad_fixed(w, m["fixed_len"])

    def _run(self, m, wavs):
        out = np.zeros(len(wavs))
        for s in range(0, len(wavs), config.BATCH_SIZE):
            chunk = np.stack([self._prep(m, w) for w in wavs[s:s + config.BATCH_SIZE]])
            res = m["sess"].run(None, {m["input"]: chunk.astype(np.float32)})[m["out_idx"]]
            out[s:s + len(chunk)] = bonafide_score_to_pfake(log_softmax2(res)[:, 1])
        return out

    def predict_per_model(self, wavs):
        return {m["name"]: self._run(m, wavs) for m in self.models}

    def predict(self, wavs):
        return np.mean(np.stack(list(self.predict_per_model(wavs).values())), axis=0)


# ───────────────────────────── HF transformers ─────────────────────────────
FAKE_TOKENS = {"fake", "spoof", "spoofed", "synthetic", "generated", "deepfake", "ai", "tts", "cloned", "fraud"}
REAL_TOKENS = {"real", "bonafide", "bona", "fide", "genuine", "human", "original", "authentic", "natural"}


def find_fake_index(id2label):
    items = {int(k): str(v) for k, v in id2label.items()}
    for i, lab in items.items():
        if set(re.split(r"[^a-z]+", lab.lower())) & FAKE_TOKENS:
            return i, lab
    if len(items) == 2:
        for i, lab in items.items():
            if set(re.split(r"[^a-z]+", lab.lower())) & REAL_TOKENS:
                j = [k for k in items if k != i][0]
                return j, items[j]
    if config.FAKE_LABEL_INDEX is not None:
        j = int(config.FAKE_LABEL_INDEX)
        return j, items.get(j, str(j))
    log.warning("fake 라벨을 찾지 못해 index 1 사용: %s (FAKE_LABEL_INDEX로 지정 가능)", items)
    return 1, items.get(1, "1")


class HFDetector:
    fixed_len = None
    input_norm = "none"  # 정규화는 각 모델의 feature extractor 가 한다

    def prepare(self, y16):
        return np.asarray(y16, dtype=np.float32)

    def __init__(self, names):
        import torch
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification
        if not names:
            raise ValueError("DETECTOR_BACKEND=hf 는 DETECTOR_MODELS 지정이 필요합니다")
        self.torch = torch
        self.device = _device()
        self.models = []
        for n in names:
            fe = AutoFeatureExtractor.from_pretrained(n, token=config.HF_TOKEN)
            m = AutoModelForAudioClassification.from_pretrained(n, token=config.HF_TOKEN).eval().to(self.device)
            idx, lab = find_fake_index(m.config.id2label)
            self.models.append({"name": n, "fe": fe, "model": m, "fake_idx": idx, "fake_label": lab,
                                "labels": {int(k): v for k, v in m.config.id2label.items()}})

    @property
    def names(self):
        return [m["name"] for m in self.models]

    def info(self):
        return [{"name": m["name"], "labels": m["labels"], "fake_index": m["fake_idx"],
                 "fake_label": m["fake_label"]} for m in self.models]

    def _run(self, spec, wavs):
        torch = self.torch
        out = np.zeros(len(wavs))
        groups = {}
        for i, w in enumerate(wavs):  # 패딩 영향을 피하려 같은 길이끼리만 배치
            groups.setdefault(len(w), []).append(i)
        for idxs in groups.values():
            for s in range(0, len(idxs), config.BATCH_SIZE):
                chunk = idxs[s:s + config.BATCH_SIZE]
                inp = spec["fe"]([np.asarray(wavs[i], dtype=np.float32) for i in chunk],
                                 sampling_rate=config.MODEL_SR, return_tensors="pt", padding=True)
                inp = {k: v.to(self.device) for k, v in inp.items()}
                with torch.inference_mode():
                    logits = spec["model"](**inp).logits.float()
                out[chunk] = torch.softmax(logits, dim=-1)[:, spec["fake_idx"]].cpu().numpy()
        return out

    def predict_per_model(self, wavs):
        return {m["name"]: self._run(m, wavs) for m in self.models}

    def predict(self, wavs):
        return np.mean(np.stack(list(self.predict_per_model(wavs).values())), axis=0)


# ───────────────────────────── Mock ─────────────────────────────
class MockDetector:
    """UI·파이프라인 개발용. 4.5–6 kHz 정상 톤 피크를 '아티팩트'로 간주. 실제 탐지 성능 없음.
    fixed_len 을 주면 고정 길이 ONNX 탐지기의 입력 규칙을 흉내 낸다."""

    input_norm = "none"

    def __init__(self, fixed_len=None):
        self.fixed_len = fixed_len
        self.names = ["mock-heuristic (개발용, 실제 탐지 아님)"]

    def prepare(self, y16):
        return np.asarray(y16, dtype=np.float32)

    def info(self):
        return [{"name": self.names[0], "fixed_len": self.fixed_len}]

    def _score(self, w):
        if self.fixed_len:
            w = pad_fixed(w, self.fixed_len)
        f, _, Z = stft(np.asarray(w, dtype=np.float64), 16000, 512, 128)
        db = 10 * np.log10((np.abs(Z) ** 2).mean(axis=1) + 1e-20)
        band = (f >= 4500) & (f < 6000)
        peak = db[band].max() - np.median(db[band])
        return 1.0 / (1.0 + np.exp(-(peak - 9.0) / 2.5))

    def predict_per_model(self, wavs):
        return {self.names[0]: np.array([self._score(w) for w in wavs])}

    def predict(self, wavs):
        return self.predict_per_model(wavs)[self.names[0]]


_detector = None


def get_detector():
    global _detector
    if _detector is None:
        b = config.DETECTOR_BACKEND
        if b == "mock":
            _detector = MockDetector()
        elif b == "hf":
            _detector = HFDetector(config.DETECTOR_MODELS)
        else:  # onnx (기본)
            _detector = OnnxDetector(config.ONNX_MODELS)
    return _detector
