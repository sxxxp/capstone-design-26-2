"""Training-free 설명: 시간×주파수 셀 occlusion.

각 셀(시간 TIME_CELL × 대역 BAND_EDGES)을 STFT 영역에서 가린 뒤 파형으로 복원해
탐지 모델에 넣고, fake 점수가 얼마나 떨어지는지(Δ = s_base − s_masked)를 기여도로 쓴다.
점수 s 는 기본이 log-odds(logit P(fake)) — 탐지기가 P≈0.99999 로 포화되면 Δp 는 1e-6 수준이라
사라지지만 log-odds 차이는 그대로 남는다. OCCLUSION_SCORE=prob 이면 기존 Δp.
  Δ > 0 : 그 셀이 'fake' 판단의 근거 (가리면 덜 가짜 같아짐)
  Δ < 0 : 'real' 쪽 근거이거나, 마스킹 자체가 인공적으로 보였음
black-box 방식이라 모델 구조와 무관하게 붙는다.

고정 길이 모델(AntiDeepfake 64,000 · XLSR-SLS 64,600 샘플)은 컨텍스트를 정확히 그 길이로 자른다.
음성이 그보다 짧으면 DETECTOR_PAD 에 따라 뒤를 0으로 채우거나(기본) 반복(tile)한다.
반복이면 마스크도 모든 반복본에 똑같이 적용한다
(한 곳만 가리면 나머지 복사본이 같은 정보를 계속 제공해 Δp 가 희석됨).
입력 y16 은 detector.prepare() 를 거친 파형(AntiDeepfake 는 파일 전체 layer_norm)이어야 한다.
"""
import numpy as np

from . import config
from .detector import pad_fixed
from .spectral import istft, stft

N_FFT = 512
HOP = 128


def _band_mask(f, lo, hi, nyq):
    if hi >= nyq:
        return f >= lo
    return (f >= lo) & (f < hi)


def _mask_cell(Z, f, tt, lo, hi, intervals, mode, rng, nyq):
    fi = np.where(_band_mask(f, lo, hi, nyq))[0]
    tmask = np.zeros(len(tt), dtype=bool)
    for a, b in intervals:
        tmask |= (tt >= a) & (tt < b)
    ti = np.where(tmask)[0]
    if len(fi) == 0 or len(ti) == 0:
        return Z
    Z2 = Z.copy()
    ix = np.ix_(fi, ti)
    sub = Z2[ix]
    if mode == "zero":
        Z2[ix] = sub * 1e-3
    else:  # 같은 에너지의 평탄 잡음 + 랜덤 위상: 에너지 윤곽은 두고 미세 구조만 제거
        rms = np.sqrt(np.mean(np.abs(sub) ** 2))
        Z2[ix] = rms * np.exp(1j * rng.uniform(-np.pi, np.pi, sub.shape))
    return Z2


SCORE_LABEL = {"logit": "Δlogit", "prob": "Δp"}
# 이보다 작은 기여는 의심 영역으로 묶지 않음 (단위별)
MIN_REGION_DELTA = {"logit": 0.05, "prob": 0.01}


def _score(p, kind):
    p = np.asarray(p, dtype=np.float64)
    if kind == "prob":
        return p
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log1p(-p)


def _context_len(detector, sr):
    L = getattr(detector, "fixed_len", None)
    return L if L else int(round(config.CONTEXT_SEC * sr))


def _crop_for_cell(y16, t0, t1, L, sr):
    """셀 [t0,t1) 을 포함하는 길이 L 컨텍스트와, 그 안에서 가릴 구간 목록."""
    n = len(y16)
    dur = n / sr
    if n <= L:  # 짧은 음성: 채운 입력 전체를 씀
        crop = pad_fixed(y16, L)
        if config.DETECTOR_PAD != "tile":  # 0 패딩: 원래 구간만 가림
            return crop, [(t0, t1)]
        reps = int(np.ceil(L / n))  # 반복: 모든 반복본의 같은 시점을 가림
        return crop, [(t0 + k * dur, t1 + k * dur) for k in range(reps)]
    start = int(round(((t0 + t1) / 2) * sr - L / 2))
    start = min(max(0, start), n - L)
    c0 = start / sr
    return y16[start:start + L], [(t0 - c0, t1 - c0)]


def _modes():
    m = config.OCCLUSION_MODE
    return ["noise", "zero"] if m == "both" else [m]


def consensus(a, b):
    """두 마스킹 방식의 기여도 합의: 부호가 같으면 크기가 작은 쪽, 다르면 0.
    가리는 방식에 따라 뒤집히는 셀(마스킹 아티팩트)을 근거에서 뺀다."""
    a, b = np.asarray(a), np.asarray(b)
    agree = np.sign(a) == np.sign(b)
    return np.where(agree, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def _masked_deltas(cells, bands, mode, rng, s_base, detector, kind, sr, nyq, on_cells=None, chunk=4):
    """한 마스킹 방식으로 모든 셀을 가려 (대역×시간 Δ, 시간별 전 대역 Δ) 를 구한다.
    시간 셀 chunk 개씩 나눠 예측한다 (진행률 보고 + 입력 파형을 한꺼번에 들고 있지 않게). 마스크 생성 순서는 같다."""
    n_t = len(cells)
    M = np.zeros((len(bands), n_t))
    time_imp = np.zeros(n_t)
    n_inputs = 0
    for c0 in range(0, n_t, chunk):
        inputs, job_index = [], []
        for ti in range(c0, min(n_t, c0 + chunk)):
            crop, intervals, f, tt, Z = cells[ti]
            Zall = Z
            for bi, (lo, hi) in enumerate(bands):
                Zm = _mask_cell(Z, f, tt, lo, hi, intervals, mode, rng, nyq)
                inputs.append(istft(Zm, sr, N_FFT, HOP, len(crop)))
                job_index.append((ti, bi))
                # 전 대역 마스크는 대역별 에너지를 각각 보존 (저역 에너지가 고역으로 새지 않게)
                Zall = _mask_cell(Zall, f, tt, lo, hi, intervals, mode, rng, nyq)
            inputs.append(istft(Zall, sr, N_FFT, HOP, len(crop)))
            job_index.append((ti, len(bands)))
        s_mask = _score(detector.predict(inputs), kind)
        for (ti, bi), s in zip(job_index, s_mask):
            d = float(s_base[ti] - s)
            if bi == len(bands):
                time_imp[ti] = d
            else:
                M[bi, ti] = d
        n_inputs += len(inputs)
        if on_cells:
            on_cells(min(n_t, c0 + chunk))
    return M, time_imp, n_inputs


def occlusion_map(y16, detector, sr=16000, seed=0, progress=None):
    """progress(done, total): 가린 시간 셀 수 (방식이 둘이면 total = 셀 수 × 2)."""
    rng = np.random.default_rng(seed)
    dur = len(y16) / sr
    cell = config.TIME_CELL
    n_t = int(np.ceil(dur / cell - 1e-9))
    bands = list(zip(config.BAND_EDGES[:-1], config.BAND_EDGES[1:]))
    nyq = sr / 2.0
    L = _context_len(detector, sr)

    cells, time_edges = [], []
    for ti in range(n_t):
        t0, t1 = ti * cell, min(dur, (ti + 1) * cell)
        time_edges.append([round(t0, 3), round(t1, 3)])
        crop, intervals = _crop_for_cell(y16, t0, t1, L, sr)
        f, tt, Z = stft(crop, sr, N_FFT, HOP)
        cells.append((crop, intervals, f, tt, Z))

    kind = config.OCCLUSION_SCORE if config.OCCLUSION_SCORE in SCORE_LABEL else "logit"
    p_base = detector.predict([c[0] for c in cells])
    s_base = _score(p_base, kind)

    modes = _modes()
    per_mode, n_forward = {}, len(cells)
    total = n_t * len(modes)
    for k, mode in enumerate(modes):  # 방식별로 바로 예측하고 버림
        cb = (lambda done, k=k: progress(k * n_t + done, total)) if progress else None
        M_m, T_m, n = _masked_deltas(cells, bands, mode, rng, s_base, detector, kind, sr, nyq, on_cells=cb)
        per_mode[mode] = (M_m, T_m)
        n_forward += n
    if len(modes) == 2:
        (Ma, Ta), (Mb, Tb) = per_mode[modes[0]], per_mode[modes[1]]
        M, time_imp = consensus(Ma, Mb), consensus(Ta, Tb)
        pos = (Ma > 0) | (Mb > 0)
        agreement = float(((Ma > 0) & (Mb > 0)).sum() / max(1, pos.sum()))
    else:
        M, time_imp = per_mode[modes[0]]
        agreement = None
    return {
        "bands": [[int(lo), int(hi)] for lo, hi in bands],
        "band_meaning": [config.BAND_MEANING.get((lo, hi), "") for lo, hi in bands],
        "time_edges": time_edges,
        "matrix": np.round(M, 4).tolist(),        # [band][time]
        "time_importance": np.round(time_imp, 4).tolist(),
        "context_base_prob": np.round(np.asarray(p_base), 4).tolist(),
        "context_sec": round(L / sr, 3),
        "tiled_short_input": len(y16) <= L and config.DETECTOR_PAD == "tile",
        "padded_short_input": len(y16) < L,
        "pad_mode": config.DETECTOR_PAD,
        "input_norm": getattr(detector, "input_norm", "none"),
        "mode": "+".join(modes),
        "mask_agreement": None if agreement is None else round(agreement, 3),  # 양(+) 셀 중 두 방식 모두 양인 비율
        "score": kind,
        "score_label": SCORE_LABEL[kind],
        "n_forward": n_forward,
    }


def local_windows(y16, detector, sr=16000):
    """구간별 창. 고정 길이 모델은 그 길이, 아니면 LOCAL_WIN."""
    L = getattr(detector, "fixed_len", None)
    win_n = L if L else int(round(config.LOCAL_WIN * sr))
    hop_n = int(round(config.LOCAL_HOP * sr))
    n = len(y16)
    if n <= win_n:
        return [y16], [(0.0, n / sr)]
    starts = list(range(0, n - win_n + 1, hop_n))
    if starts[-1] + win_n < n:
        starts.append(n - win_n)
    return [y16[s:s + win_n] for s in starts], [(s / sr, (s + win_n) / sr) for s in starts]


def build_curve(spans, p):
    return [{"start": round(a, 3), "end": round(b, 3), "center": round((a + b) / 2, 3),
             "p_fake": round(float(v), 4)} for (a, b), v in zip(spans, p)]


def top_regions(occ, k=5, rel_thresh=0.25, abs_thresh=None):
    """같은 대역에서 인접한 양(+)의 셀을 합쳐 의심 영역 R1..Rk 로 만든다.
    delta_p_max 필드명은 JSON 계약 때문에 유지하지만 단위는 occ["score"] 를 따른다."""
    if abs_thresh is None:
        abs_thresh = MIN_REGION_DELTA[occ.get("score", "prob")]
    M = np.asarray(occ["matrix"])
    if M.size == 0 or M.max() <= abs_thresh:
        return []
    thr = max(abs_thresh, rel_thresh * M.max())
    regions = []
    for bi in range(M.shape[0]):
        ti = 0
        while ti < M.shape[1]:
            if M[bi, ti] >= thr:
                tj = ti
                while tj + 1 < M.shape[1] and M[bi, tj + 1] >= thr:
                    tj += 1
                seg = M[bi, ti:tj + 1]
                regions.append({
                    "band_index": bi,
                    "f_lo": occ["bands"][bi][0], "f_hi": occ["bands"][bi][1],
                    "band_meaning": occ["band_meaning"][bi],
                    "t_start": occ["time_edges"][ti][0], "t_end": occ["time_edges"][tj][1],
                    "delta_p_max": round(float(seg.max()), 4),
                    "delta_p_sum": round(float(seg.sum()), 4),
                })
                ti = tj + 1
            else:
                ti += 1
    regions.sort(key=lambda r: r["delta_p_max"], reverse=True)
    regions = regions[:k]
    for i, r in enumerate(regions):
        r["id"] = f"R{i + 1}"
    return regions


def band_summary(occ):
    M = np.clip(np.asarray(occ["matrix"]), 0, None)
    tot = M.sum()
    return [{"f_lo": lo, "f_hi": hi, "meaning": occ["band_meaning"][bi],
             "positive_sum": round(float(M[bi].sum()), 4),
             "share": round(float(M[bi].sum()) / tot, 4) if tot > 0 else 0.0}
            for bi, (lo, hi) in enumerate(occ["bands"])]
