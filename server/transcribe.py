"""Whisper 단어 타임스탬프 전사 (선택). 의심 구간에 '어떤 말'이 있었는지 붙이는 용도."""
import logging

import numpy as np

from . import config

log = logging.getLogger("asr")
_pipe = None


def _get():
    global _pipe
    if _pipe is None:
        import torch
        from transformers import pipeline
        cuda = config.ASR_DEVICE in ("auto", "cuda") and torch.cuda.is_available()
        _pipe = pipeline("automatic-speech-recognition", model=config.ASR_MODEL,
                         device=0 if cuda else -1,
                         dtype=torch.float16 if cuda else torch.float32,
                         token=config.HF_TOKEN)
    return _pipe


def transcribe(y16):
    if not config.ASR_ENABLED:
        return None
    gen = {"task": "transcribe"}
    if config.ASR_LANGUAGE.lower() not in ("auto", ""):
        gen["language"] = config.ASR_LANGUAGE
    try:
        out = _get()({"raw": np.asarray(y16, dtype=np.float32), "sampling_rate": config.MODEL_SR},
                     return_timestamps="word", generate_kwargs=gen)
    except Exception as e:  # ASR 실패해도 분석은 계속
        log.warning("ASR 실패: %s", e)
        return None
    words = []
    for c in out.get("chunks", []):
        s, e = c.get("timestamp", (None, None))
        if s is None:
            continue
        words.append({"text": c["text"].strip(), "start": round(float(s), 2),
                      "end": round(float(e if e is not None else s + 0.3), 2)})
    return {"text": out.get("text", "").strip(), "words": words, "model": config.ASR_MODEL}


def words_in(words, t0, t1):
    if not words:
        return []
    return [w["text"] for w in words if w["end"] > t0 and w["start"] < t1]
