"""수치 근거(evidence) → 자연어 설명.

LLM은 판단하지 않고 '번역'만 한다: 입력 JSON에 있는 숫자만 인용하도록 지시하고,
출력에 등장한 숫자가 evidence 에 실제로 있는지 사후 검증(grounding check)한다.
"""
import json
import logging
import re

from . import config

log = logging.getLogger("explainer")

SYSTEM_PROMPT = """너는 음성 포렌식 분석 보조자다. 사용자에게 딥페이크 음성 탐지 결과를 한국어로 설명한다.
읽는 사람은 신호처리 전문가가 아니다. 숫자를 늘어놓지 말고 "그래서 무슨 뜻인지"를 쉬운 말로 이어서 설명한다.
규칙:
1. 아래 EVIDENCE JSON에 있는 수치만 인용한다. 새로운 숫자, 추정치, 확률을 만들어내지 않는다. 숫자는 꼭 필요한 것만 쓴다.
2. findings 는 이미 계산된 해석이다. 결론 → 모델이 본 곳 → 교차 확인 순서로, 뒤 내용이 앞 결론의 이유가 되게 쓴다.
3. 의심 영역은 [R1], [R2] 처럼 id로 가리키고, findings.region_readings 의 해석을 따른다.
4. findings.cross_checks 의 relation 이 agree 면 "모델 근거와 신호처리 측정이 같은 곳을 가리킨다", independent 면 "별도 근거",
   weak 면 "약한 근거"로 쓴다. 탐지 모델과 음향 단서가 다른 방향이면 엇갈린다고 분명히 말한다.
5. 최종 판단을 단정하지 말고, 마지막에 한계를 한두 문장으로 적는다.
6. 네 소제목 아래에 각각 최소 한 문장을 쓴다. regions_suppressed 가 true 면 의심 영역을 표시하지 않았다고 쓴다.
   partial.suspected 가 true 면 "전체 평균으로는 실제 쪽(또는 경계)이지만 partial.window 구간 하나만 다른 구간보다 두드러지게 합성 쪽이라
   일부 구간만 합성됐을 가능성이 있다"고 결론에 쓴다. 이때 결론을 "실제 음성"으로 단정하지 않는다.
   regions_local_peak 가 true 면 "전체 판정은 실제 쪽이지만 한 구간만 강하게 튀어 그 구간을 부분 합성 가능성으로 표시한 약한 근거"라고 쓴다.
출력 형식 (마크다운 없이 아래 소제목만 사용):
결론:
모델이 본 곳:
교차 확인:
한계:"""


def verdict_label(p, partial=None):
    if p < 0.7 and partial and partial.get("suspected"):
        return "일부 구간 합성 의심"
    if p >= 0.7:
        return "합성 의심 높음"
    if p >= 0.4:
        return "판단 보류(경계)"
    return "실제 음성에 가까움"


SECTIONS = ("결론:", "모델이 본 곳:", "교차 확인:", "한계:")
UNIT_MEANING = {
    "logit": "가리면 fake 쪽 로그 오즈(log-odds)가 이만큼 내려감. 클수록 판단 근거",
    "prob": "가리면 fake 확률이 이만큼 내려감. 클수록 판단 근거",
}

# 8개 대역을 비전문가용 세 묶음으로: (짧은 이름, 뜻)
BAND_GROUPS = {
    "pitch": ("저역(목소리 높낮이)", "성대 진동으로 생기는 목소리 높낮이와 저역 잡음이 담기는 곳"),
    "formant": ("중역(발음·모음)", "입과 목의 울림(포먼트)으로 모음과 발음이 만들어지는 곳"),
    "texture": ("고역(숨소리·마찰음 질감)", "숨소리나 '스' 같은 마찰음의 질감이 담기는 곳으로, 음성 합성기(보코더) 흔적이 잘 드러나는 곳"),
}


def _group_of(f_lo):
    return "pitch" if f_lo < 300 else "formant" if f_lo < 3000 else "texture"


def _pct(x):
    return f"{x * 100:.0f}%"


def _fmt_khz(hz):
    return f"{hz / 1000:.1f} kHz" if hz >= 1000 else f"{hz:.0f} Hz"


def _region_reading(r, top_delta):
    loc = r.get("local") or {}
    sp = loc.get("speech_ratio")
    pause = sp is not None and sp < 0.5
    where = "쉼 구간" if pause else "말소리 구간"
    rel = r["delta_p_max"] / top_delta if top_delta > 0 else 0
    strength = "가장 강한" if rel >= 0.999 else "강한" if rel >= 0.75 else "중간 정도의" if rel >= 0.4 else "약한"
    s = f"{r['t_start']:.1f}–{r['t_end']:.1f}초 {where}의 {BAND_GROUPS[_group_of(r['f_lo'])][0]}"
    if r.get("words"):
        s += f"('{' '.join(r['words'])}')"
    s += f"이 {strength} 근거입니다."
    support = []
    if pause and (loc.get("digital_silence_ratio") or 0) > 0.2:
        support.append("이 쉼은 잡음이 전혀 없는 디지털 무음이라 신호처리 측정과도 맞습니다")
    if loc.get("f0_micro_var_pct") is not None and loc["f0_micro_var_pct"] < config.HEURISTICS["f0_micro_var_pct_low"]:
        support.append("이 구간 목소리 높낮이가 사람보다 지나치게 매끈해 신호처리 측정과도 맞습니다")
    if support:
        s += " " + ", ".join(support) + "."
    return {"id": r["id"], "text": s, "supported": bool(support), "pause": pause}


def interpret(result):
    """XAI(가리기) 결과와 음향 단서를 묶어 '그래서 무슨 뜻인지'를 계산한다.
    여기서 쓴 숫자는 evidence.findings 에 남아 grounding 검증 대상이 된다."""
    import numpy as np
    occ = result.get("occlusion") or {}
    lc = result["local_curve"]
    f = {"windows": {"n": len(lc), "n_fake_side": int(sum(w["p_fake"] >= 0.5 for w in lc))}}

    M = np.clip(np.asarray(occ.get("matrix") or [[]], float), 0, None)
    tot = float(M.sum()) if M.size else 0.0
    if tot > 0 and not occ.get("regions_suppressed"):
        flat = np.sort(M.ravel())[::-1]
        f["top10_share"] = round(float(flat[:max(1, int(np.ceil(0.1 * flat.size)))].sum() / tot), 3)
        f["max_delta"] = round(float(M.max()), 3)
        g = {k: 0.0 for k in BAND_GROUPS}
        for bi, (lo, _hi) in enumerate(occ["bands"]):
            g[_group_of(lo)] += float(M[bi].sum()) / tot
        f["group_share"] = {k: round(v, 3) for k, v in g.items()}
        sr = occ.get("speech_ratio")
        if sr and len(sr) == M.shape[1]:
            pause = np.array([s is not None and s < 0.5 for s in sr])
            f["pause_share"] = round(float(M[:, pause].sum() / tot), 3)
            f["pause_time_share"] = round(float(pause.mean()), 3)

    regions = result["regions"]
    top = max((r["delta_p_max"] for r in regions), default=0)
    readings = [_region_reading(r, top) for r in regions]
    f["region_readings"] = {x["id"]: x["text"] for x in readings}

    # 음향 단서 ↔ 모델 근거 교차 확인
    checks = []
    pause_ids = [x["id"] for x in readings if x["pause"] and x["supported"]]
    low = config.HEURISTICS["f0_micro_var_pct_low"]
    f0_ids = [r["id"] for r in regions if (r.get("local") or {}).get("f0_micro_var_pct") is not None
              and r["local"]["f0_micro_var_pct"] < low]
    pause_heavy = f.get("pause_share", 0) >= max(0.3, 1.5 * f.get("pause_time_share", 0))
    for c in result["cues"]:
        if c.get("flag") != "suspicious":
            continue
        cid, v = c["id"], c.get("value")
        if cid == "digital_silence":
            t = (f"쉼 구간의 {_pct(v)}가 잡음 하나 없는 디지털 무음입니다. "
                 "실제 녹음의 쉼에는 방 잡음이 남으므로 합성·편집 흔적일 수 있습니다.")
            if pause_ids or pause_heavy:
                ids = "".join(f"[{i}]" for i in pause_ids)
                checks.append(("agree", t + f" 모델도 쉼 구간을 근거로 삼아{(' (' + ids + ')') if ids else ''} 두 근거가 같은 곳을 가리킵니다."))
            else:
                checks.append(("independent", t + " 모델 근거와 위치는 겹치지 않아 별도 근거입니다."))
        elif cid == "f0_micro":
            t = "목소리 높낮이의 미세한 흔들림이 사람보다 작습니다(지나치게 매끈한 피치)."
            if f0_ids or f.get("group_share", {}).get("pitch", 0) >= 0.25:
                ids = "".join(f"[{i}]" for i in f0_ids)
                checks.append(("agree", t + (f" 모델도 {ids} 구간을 근거로 삼아 서로 맞습니다." if ids else " 모델도 저역(목소리 높낮이)을 주요 근거로 삼아 서로 맞습니다.")))
            else:
                checks.append(("independent", t + " 모델이 주로 본 곳과는 달라 별도 근거입니다."))
        elif cid == "f0_range":
            checks.append(("weak", "억양 폭이 좁아 단조롭습니다. 낭독이나 짧은 발화도 그럴 수 있어 약한 근거입니다."))
        elif cid == "spectral_cliff":
            hz = (c.get("extra") or {}).get("cliff_hz")
            at = f"{_fmt_khz(hz)} 위에서" if hz else "고역에서"
            if hz and hz >= 15000:  # MP3·AAC 저역통과 위치 (보통 16–20 kHz)
                checks.append(("weak", f"{at} 소리가 벽처럼 끊깁니다. 이 위치는 MP3·AAC 같은 압축 음원에서 흔해 약한 근거입니다."))
            else:
                checks.append(("independent", f"{at} 소리가 벽처럼 끊깁니다. 낮은 품질로 합성한 뒤 늘렸거나 통화 코덱을 거친 흔적일 수 있고, "
                                              "원본 음원에서 모델과 따로 잰 값이라 독립적인 근거입니다."))
        elif cid == "bw_consistency":
            checks.append(("independent", "구간마다 녹음 대역폭이 크게 달라, 다른 출처의 음성을 이어붙였을 가능성이 있습니다. "
                                          "원본 음원에서 모델과 따로 잰 값이라 독립적인 근거입니다."))
    f["cross_checks"] = [{"relation": r, "text": t} for r, t in checks]
    # 의심 영역 안에서 신호처리 측정이 같은 방향인 것 (전체 단서가 정상이어도 구간 단위로는 맞을 수 있음)
    f["region_support"] = [x["id"] for x in readings if x["supported"]]
    return f


def build_evidence(result):
    regions = [{k: r[k] for k in ("id", "t_start", "t_end", "f_lo", "f_hi", "band_meaning",
                                  "delta_p_max", "words", "local") if k in r}
               for r in result["regions"]]
    cues = [{k: c.get(k) for k in ("id", "name", "value", "unit", "flag", "reference", "extra", "ref_percentile")
             if c.get(k) is not None} for c in result["cues"]]
    bands = sorted(result["band_summary"], key=lambda b: b["share"], reverse=True)[:3]
    lc = result["local_curve"]
    peak = max(lc, key=lambda x: x["p_fake"]) if lc else None
    score = (result.get("occlusion") or {}).get("score", "prob")
    return {
        "contribution_unit": {"score": score, "meaning": UNIT_MEANING.get(score, "")},
        # 모든 창이 실제 쪽이라 의심 영역을 표시하지 않았는지 (기준: 최대 창 P(fake) < regions_min_p_fake)
        "regions_suppressed": bool((result.get("occlusion") or {}).get("regions_suppressed")),
        "regions_min_p_fake": (result.get("occlusion") or {}).get("regions_min_p_fake"),
        # 실제 쪽 판정이지만 한 시간 칸만 튀어 그 구간만 약한 근거로 표시했는지
        "regions_local_peak": bool((result.get("occlusion") or {}).get("regions_local_peak")),
        "peak_time": (result.get("occlusion") or {}).get("peak_time"),
        "peak_delta": (result.get("occlusion") or {}).get("peak_delta"),
        "regions_peak_min_delta": (result.get("occlusion") or {}).get("regions_peak_min_delta"),
        "overall": {"p_fake": round(result["overall"]["p_fake"], 3),
                    "aggregation": result["overall"].get("aggregation", ""),
                    "p_fake_max_window": round(result["overall"].get("p_fake_max_window", result["overall"]["p_fake"]), 3),
                    "verdict": verdict_label(result["overall"]["p_fake"], result["overall"].get("partial")),
                    "per_model": {k: round(v, 3) for k, v in result["overall"]["per_model"].items()}},
        # 일부 구간 합성 의심 판정 (최대 창이 다른 창보다 두드러지게 fake 쪽인지)
        "partial": result["overall"].get("partial"),
        "most_suspicious_window": peak,
        "top_bands": [{"f_lo": b["f_lo"], "f_hi": b["f_hi"], "meaning": b["meaning"],
                       "share": b["share"]} for b in bands],
        "regions": regions,
        "acoustic_cues": cues,
        "findings": interpret(result),
        "transcript": (result.get("transcript") or {}).get("text"),
        "duration_sec": round(result["meta"]["duration"], 2),
    }


# ───────────────────────────── 템플릿 (LLM 없이) ─────────────────────────────
def template_explanation(ev):
    o, f = ev["overall"], ev["findings"]
    p = o["p_fake"]
    w = ev.get("most_suspicious_window")
    n, k = f["windows"]["n"], f["windows"]["n_fake_side"]
    checks = f["cross_checks"]
    rel = {c["relation"] for c in checks}

    # 1) 결론 — 판정, 구간별 일관성, 근거끼리 맞는지
    lines = ["결론:"]
    verdict = ("합성 음성일 가능성이 매우 높습니다" if p >= 0.95 else "합성 음성일 가능성이 높습니다" if p >= 0.7
               else "합성인지 판단하기 어려운 경계에 있습니다" if p >= 0.4 else "실제 사람 목소리에 가깝습니다")
    lines.append(f"이 음성은 {verdict} (탐지 모델 판정 {_pct(p)}).")
    pa = ev.get("partial") or {}
    if pa.get("suspected"):
        a, b = pa["window"]
        lines.append(f"하지만 {a:g}–{b:g}초 구간만 합성 쪽으로 두드러지게 튀어({_pct(pa['p_fake'])}, 나머지 구간 중앙값 "
                     f"{_pct(pa['median_p_fake'])}) 일부 구간만 합성됐을 가능성이 있습니다. 전체 평균은 짧은 합성 구간을 묻어 버리므로 "
                     "이 구간을 따로 확인해야 합니다. 통화 코덱을 거친 음성에서는 이 판정이 진짜 음성에도 가끔 나옵니다.")
    elif p < 0.4 and k and w:
        lines.append(f"다만 {n}개 구간 중 {k}개는 모델이 합성 쪽으로 봤고, 특히 {w['start']:.1f}–{w['end']:.1f}초가 "
                     f"가장 의심스럽습니다({_pct(w['p_fake'])}). 일부만 합성됐거나 노래·잡음 때문에 모델이 흔들린 것일 수 있습니다. "
                     "아래 '모델이 본 곳'은 이렇게 합성 쪽으로 기운 부분이 무엇 때문이었는지를 보여 줍니다.")
    elif p >= 0.4 and n > 1:
        if k == n:
            lines.append(f"파일을 나눈 {n}개 구간 모두 합성 쪽이라 판단이 처음부터 끝까지 일관됩니다.")
        elif w:
            lines.append(f"{n}개 구간 중 {k}개가 합성 쪽이고, {w['start']:.1f}–{w['end']:.1f}초가 가장 의심스럽습니다.")
    if p >= 0.4:
        if "agree" in rel:
            lines.append("모델이 근거로 삼은 곳을 신호처리 측정도 똑같이 가리켜, 두 근거가 서로 맞습니다.")
        elif f.get("region_support"):
            ids = "".join(f"[{i}]" for i in f["region_support"])
            lines.append(f"모델이 근거로 삼은 곳 중 {ids}에서는 신호처리 측정도 같은 방향이라 두 근거가 맞습니다.")
            if "independent" in rel:
                lines.append("그 밖에도 모델과 따로 잰 신호처리 단서가 합성 가능성을 보여 줍니다.")
        elif "independent" in rel:
            lines.append("모델 근거와 위치는 다르지만, 신호처리 측정도 따로 합성 가능성을 보여 줍니다.")
        else:
            lines.append("다만 사람이 잴 수 있는 신호처리 단서로는 확인되지 않아, 모델 혼자 내린 판단입니다.")
    elif rel & {"agree", "independent"}:
        lines.append("반면 신호처리 단서 일부는 합성 쪽을 가리켜 두 근거가 엇갈립니다(교차 확인 참고).")
    elif "weak" in rel:
        lines.append("신호처리 단서 중 걸리는 것은 약한 근거뿐이라 판단을 뒤집지는 않습니다.")

    # 2) 모델이 본 곳 — 가리기(occlusion) 결과의 해석
    lines += ["", "모델이 본 곳:"]
    lines.append("음성을 짧은 시간 × 주파수 칸으로 나눠 한 칸씩 가려 보고, 가렸을 때 합성 판단이 약해지는 칸을 모델의 근거로 봤습니다.")
    if ev.get("regions_suppressed"):
        lines.append(f"모든 창의 fake 확률이 {ev['regions_min_p_fake']:.1f} 미만(최대 {o['p_fake_max_window']:.3f})이라 "
                     "의심 영역을 표시하지 않습니다. 히트맵의 빨간 칸은 판단 근거가 아니라 상대적으로 덜 실제 같은 곳일 뿐입니다.")
    elif not ev["regions"]:
        lines.append("가렸을 때 합성 판단이 눈에 띄게 약해지는 칸이 없습니다.")
    else:
        if ev.get("regions_local_peak"):
            a, b = ev["peak_time"]
            lines.append(f"모든 창의 fake 확률은 {ev['regions_min_p_fake']:.1f} 미만(최대 {o['p_fake_max_window']:.3f})이지만, "
                         f"{a:g}–{b:g}초 칸 하나를 가렸을 때만 합성 판단이 크게 약해졌습니다(Δlogit {ev['peak_delta']:g}). "
                         "그 구간만 의심 영역으로 표시합니다. 일부만 합성된 음성에서 나타나는 모습이지만, "
                         "전체 판정이 실제 쪽이라 약한 근거입니다.")
        gs = f.get("group_share") or {}
        if gs:
            gk, gv = max(gs.items(), key=lambda x: x[1])
            if gv >= 0.5:
                lines.append(f"근거의 {_pct(gv)}가 {BAND_GROUPS[gk][0]}에 있습니다. {BAND_GROUPS[gk][1]}입니다.")
            else:
                lines.append("근거가 한 대역에 몰리지 않고 저역·중역·고역에 고루 퍼져 있습니다.")
        if "pause_share" in f:
            if f["pause_share"] >= max(0.3, 1.5 * f["pause_time_share"]):
                lines.append(f"시간으로 보면 근거의 {_pct(f['pause_share'])}가 말소리가 아닌 쉼 구간에 있습니다. "
                             "모델이 말소리 자체보다 쉼을 처리한 방식(잡음이 있는지 등)을 보고 판단했다는 뜻입니다.")
            elif f["pause_share"] < 0.2:
                lines.append("시간으로 보면 근거는 대부분 실제 말소리 구간에 있습니다.")
        if ev["contribution_unit"]["score"] == "logit" and f.get("max_delta", 1) < 0.5 and p >= 0.9:
            lines.append("다만 어느 칸을 가려도 판단이 거의 바뀌지 않았습니다. 모델이 파일 전체에서 합성 특징을 보고 있어 "
                         "한 지점이 결정적이지 않다는 뜻이므로, 아래 구간은 '상대적으로 더 기여한 곳'으로 읽어야 합니다.")
        elif f.get("top10_share", 0) >= 0.5:
            lines.append("근거가 몇몇 칸에 몰려 있어, 아래 구간을 직접 들어 보면 판단 이유를 확인할 수 있습니다.")
        for r in ev["regions"][:3]:
            lines.append(f"[{r['id']}] {f['region_readings'][r['id']]}")
        if len(ev["regions"]) > 3:
            lines.append("나머지 구간은 '의심 영역' 목록에서 볼 수 있습니다.")

    # 3) 교차 확인 — 모델과 독립적인 신호처리 측정이 위 근거를 뒷받침하는지
    lines += ["", "교차 확인:"]
    for c in checks:
        lines.append(c["text"])
    if not checks:
        if p >= 0.4:
            lines.append("피치 흔들림, 억양 폭, 무음, 고역 대역폭 같은 신호처리 단서는 모두 사람 음성 범위 안입니다. "
                         "모델이 사람이 재기 어려운 미세한 패턴을 본 것일 수 있습니다.")
        else:
            lines.append("피치 흔들림, 억양 폭, 무음, 고역 대역폭 같은 신호처리 단서도 모두 사람 음성 범위 안입니다.")

    lines += ["", "한계:"]
    lines.append("공개 탐지 모델은 주로 영어·특정 TTS로 학습되어 한국어나 통화 코덱 음성에서는 오판할 수 있고, "
                 "신호처리 단서의 기준값은 경험적인 값이라 단독 근거로 쓰면 안 됩니다.")
    return "\n".join(lines)


# ───────────────────────────── LLM 백엔드 ─────────────────────────────
_local = None


def _messages(ev):
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "EVIDENCE:\n" + json.dumps(ev, ensure_ascii=False, indent=1)}]


def _api(ev):
    from huggingface_hub import InferenceClient
    client = InferenceClient(model=config.EXPLAINER_API_MODEL, token=config.HF_TOKEN)
    r = client.chat_completion(messages=_messages(ev), max_tokens=900, temperature=0.2)
    return r.choices[0].message.content, config.EXPLAINER_API_MODEL


def _openai(ev):
    """OpenAI Chat Completions (표준 라이브러리 HTTP, 추가 의존성 없음). 판단은 하지 않고 evidence 를 문장으로 옮김."""
    import urllib.error
    import urllib.request
    if not config.OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY 없음")
    body = json.dumps({"model": config.OPENAI_MODEL, "messages": _messages(ev),
                       "max_completion_tokens": 1200}).encode("utf-8")
    req = urllib.request.Request(config.OPENAI_BASE_URL.rstrip("/") + "/chat/completions", data=body, method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {config.OPENAI_API_KEY}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            data = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}") from None
    return data["choices"][0]["message"]["content"], data.get("model", config.OPENAI_MODEL)


def _local_llm(ev):
    global _local
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if _local is None:
        tok = AutoTokenizer.from_pretrained(config.EXPLAINER_LOCAL_MODEL)
        dev = "cuda" if torch.cuda.is_available() and config.EXPLAINER_DEVICE != "cpu" else "cpu"
        if dev == "cuda":  # Turing(RTX 20xx) 등 bf16 미지원 GPU는 fp16
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
        else:
            dtype = torch.float32
        mdl = AutoModelForCausalLM.from_pretrained(
            config.EXPLAINER_LOCAL_MODEL, dtype=dtype).to(dev).eval()
        _local = (tok, mdl, dev)
    tok, mdl, dev = _local
    # EXAONE 4.0 은 추론/비추론 겸용 — 숫자 '번역'만 하면 되므로 비추론 모드(enable_thinking=False)
    prompt = tok.apply_chat_template(_messages(ev), tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False)
    ids = tok(prompt, return_tensors="pt").to(dev)
    with torch.inference_mode():
        out = mdl.generate(**ids, max_new_tokens=800, do_sample=False)
    text = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    return text, config.EXPLAINER_LOCAL_MODEL


# ───────────────────────────── grounding check ─────────────────────────────
def _numbers_in(obj, acc):
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        v = abs(float(obj))  # 출력 쪽 정규식은 부호를 떼고 읽으므로 절댓값으로 비교 (-120 dBFS → 120)
        acc.update({v, round(v, 1), round(v, 2), round(v, 3), round(v * 100, 0), round(v * 100, 1),
                    round(v / 1000, 1), round(v / 1000, 2)})
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers_in(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers_in(v, acc)
    elif isinstance(obj, str):
        for m in re.findall(r"\d+(?:\.\d+)?", obj):
            acc.add(float(m))


def grounding_check(text, ev):
    allowed = set()
    _numbers_in(ev, allowed)
    clean = re.sub(r"\[R\d+\]", "", text)
    bad = []
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)", clean):
        v = float(m.group(1))
        if v in allowed or v <= 10 and v == int(v):  # 작은 정수(순서·개수)는 허용
            continue
        if any(abs(v - a) <= max(0.0051, 0.006 * abs(a)) for a in allowed):
            continue
        bad.append(m.group(1))
    return {"ungrounded_numbers": sorted(set(bad)), "ok": not bad}


def empty_sections(text):
    """네 소제목 중 빠졌거나 아래에 내용이 없는 것."""
    pos = [(text.find(h), h) for h in SECTIONS]
    missing = [h for p, h in pos if p < 0]
    found = sorted((p, h) for p, h in pos if p >= 0)
    for i, (p, h) in enumerate(found):
        end = found[i + 1][0] if i + 1 < len(found) else len(text)
        if not text[p + len(h):end].strip():
            missing.append(h)
    return missing


def explain(result):
    ev = build_evidence(result)
    mode = config.EXPLAINER
    order = {"template": ["template"], "openai": ["openai", "template"], "api": ["api", "template"], "local": ["local", "template"],
             "auto": ["local", "template"]}.get(mode, ["template"])
    errors = []
    for backend in order:
        try:
            if backend == "openai":
                text, model = _openai(ev)
            elif backend == "api":
                text, model = _api(ev)
            elif backend == "local":
                text, model = _local_llm(ev)
            else:
                text, model = template_explanation(ev), "template (rule-based)"
            if backend != "template" and (gaps := empty_sections(text)):
                # 작은 LLM 이 소제목만 쓰고 내용을 비우는 경우 → 규칙 기반 템플릿으로 대체
                raise ValueError(f"빈 소제목 {', '.join(gaps)}")
            return {"text": text.strip(), "backend": backend, "model": model,
                    "grounding": grounding_check(text, ev), "evidence": ev, "errors": errors}
        except Exception as e:
            log.warning("explainer %s 실패: %s", backend, e)
            errors.append(f"{backend}: {type(e).__name__}: {e}"[:300])
    raise RuntimeError("설명 생성 실패")
