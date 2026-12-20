"""모델과 독립적인 신호처리 기반 음향 단서.

단서는 '가짜의 증거'가 아니라 탐지 모델 판단을 교차검증하는 참고치다.
임계값은 config.HEURISTICS(약한 근거) 또는 reference_stats.json(실제 음성 분포)을 쓴다.
"""
import json
import os

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import welch

from . import config

HOP_S = 0.01


# ─────────────────────────── 프레임 단위 트랙 ───────────────────────────
def frame_energy_db(y, sr, win_s=0.025, hop_s=HOP_S):
    win, hop = int(sr * win_s), int(sr * hop_s)
    if len(y) < win:
        return np.array([]), np.array([])
    n = 1 + (len(y) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    e = np.mean(y[idx].astype(np.float64) ** 2, axis=1)
    t = (np.arange(n) * hop + win / 2) / sr
    return t, 10 * np.log10(e + 1e-20)


def yin_f0(y, sr=16000, fmin=60.0, fmax=400.0, hop_s=HOP_S, win=480, thresh=0.15):
    """벡터화 YIN + 포물선 보간 (프레임 지터 측정을 위해 서브샘플 정밀도 필요)."""
    hop = int(sr * hop_s)
    tau_max, tau_min = int(sr / fmin), int(sr / fmax)
    L = win + tau_max + 1
    if len(y) < L:
        return np.array([]), np.array([]), np.array([])
    n = 1 + (len(y) - L) // hop
    idx = np.arange(L)[None, :] + hop * np.arange(n)[:, None]
    x = y[idx].astype(np.float64)
    nfft = 1 << int(np.ceil(np.log2(L + win)))
    X = np.fft.rfft(x, nfft)
    W0 = np.fft.rfft(x[:, :win], nfft)
    r = np.fft.irfft(np.conj(W0) * X, nfft)[:, :tau_max + 1]
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(x ** 2, axis=1)], axis=1)
    taus = np.arange(tau_max + 1)
    E0 = cs[:, win] - cs[:, 0]
    Et = cs[:, taus + win] - cs[:, taus]
    d = np.maximum(E0[:, None] + Et - 2 * r, 0.0)
    cm = np.ones_like(d)
    csd = np.cumsum(d[:, 1:], axis=1)
    cm[:, 1:] = d[:, 1:] * taus[1:] / np.maximum(csd, 1e-12)

    f0 = np.full(n, np.nan)
    conf = np.ones(n)
    seg = cm[:, tau_min:tau_max]
    below = seg < thresh
    for i in range(n):
        if below[i].any():
            k = int(np.argmax(below[i]))
            while k + 1 < seg.shape[1] and seg[i, k + 1] < seg[i, k]:
                k += 1
        else:
            k = int(np.argmin(seg[i]))
        tau = k + tau_min
        conf[i] = cm[i, tau]
        if 1 <= tau < tau_max:
            a, b, c = cm[i, tau - 1], cm[i, tau], cm[i, tau + 1]
            den = a - 2 * b + c
            shift = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
            tau_f = tau + float(np.clip(shift, -1, 1))
        else:
            tau_f = float(tau)
        f0[i] = sr / tau_f
    t = (np.arange(n) * hop + win / 2) / sr
    return t, f0, conf


def bandwidth_track(y, sr, win_s=0.5, hop_s=0.25, rel_db=60.0):
    """창별 유효 대역폭: 평활 스펙트럼이 창 최대치 −rel_db 보다 큰 가장 높은 주파수."""
    win, hop = int(sr * win_s), int(sr * hop_s)
    n_fft = 4096 if sr >= 32000 else 2048
    out = []
    if len(y) < win:
        return out
    for s in range(0, len(y) - win + 1, hop):
        seg = y[s:s + win]
        if np.sqrt(np.mean(seg ** 2)) < 10 ** (-60 / 20):
            continue  # 무음 창은 측정 불가
        f, P = welch(seg, sr, nperseg=min(n_fft, win))
        db = 10 * np.log10(P + 1e-30)
        db = uniform_filter1d(db, size=max(3, int(200 / (f[1] - f[0]))))
        valid = f > 100
        peak = db[valid].max()
        above = np.where(valid & (db > peak - rel_db))[0]
        bw = float(f[above[-1]]) if len(above) else 0.0
        out.append({"t": round((s + win / 2) / sr, 3), "bw_hz": round(bw, 1)})
    return out


def spectral_cliff(y, sr):
    """파일 전체 장기 스펙트럼에서 가장 가파른 하강(dB/kHz)과 그 위치."""
    f, P = welch(y, sr, nperseg=4096 if sr >= 32000 else 2048)
    db = 10 * np.log10(P + 1e-30)
    df = f[1] - f[0]
    db = uniform_filter1d(db, size=max(3, int(100 / df)))
    step = max(1, int(500 / df))
    slope = (db[step:] - db[:-step]) / (step * df / 1000.0)
    fmid = f[:-step] + step * df / 2
    ok = (fmid > 2000) & (fmid < 0.97 * sr / 2)
    if not ok.any():
        return None, None
    i = np.argmin(np.where(ok, slope, np.inf))
    return float(-slope[i]), float(fmid[i])


# ───────────────────────────── 단서 계산 ─────────────────────────────
def _load_reference():
    p = config.REFERENCE_STATS
    if p and os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return None
    return None


def _percentile_note(ref, key, value):
    if not ref or key not in ref or value is None:
        return None
    arr = np.asarray(ref[key], dtype=float)
    if arr.size < 5:
        return None
    return round(float((arr < value).mean() * 100), 1)


def micro_f0_variation(t, f0, voiced):
    """유성 구간에서 7프레임 이동평균 대비 F0 잔차의 중앙값(%) ≈ 프레임 단위 jitter."""
    vals = []
    run = []
    for i in range(len(f0)):
        if voiced[i]:
            run.append(f0[i])
        if (not voiced[i] or i == len(f0) - 1) and len(run) >= 9:
            a = np.asarray(run)
            sm = uniform_filter1d(a, size=7, mode="nearest")
            vals.extend((np.abs(a - sm) / sm)[3:-3].tolist())
        if not voiced[i]:
            run = []
    return np.asarray(vals) * 100


class Forensics:
    def __init__(self, y_orig, sr_orig, y16):
        self.sr = sr_orig
        self.t_e, self.e_db = frame_energy_db(y16, 16000)
        self.t_f0, f0, conf = yin_f0(y16, 16000)
        e_at_f0 = np.interp(self.t_f0, self.t_e, self.e_db) if len(self.t_e) else np.zeros_like(self.t_f0)
        e_max = self.e_db.max() if len(self.e_db) else 0
        self.voiced = (conf < 0.3) & (e_at_f0 > e_max - 35)
        self.f0 = np.where(self.voiced, f0, np.nan)
        self.bw = bandwidth_track(y_orig, sr_orig)
        # 무음(비음성) 프레임
        self.silence_frames = self.e_db < (e_max - 40) if len(self.e_db) else np.array([], bool)
        self.digital_silence_frames = self.e_db < -90 if len(self.e_db) else np.array([], bool)
        self.cliff_slope, self.cliff_hz = spectral_cliff(y_orig, sr_orig)
        self.ref = _load_reference()

    # 구간 요약 (의심 영역과 교차검증용)
    def local(self, t0, t1):
        out = {}
        m = (self.t_f0 >= t0) & (self.t_f0 < t1)
        mv = micro_f0_variation(self.t_f0[m], self.f0[m], self.voiced[m])
        out["voiced_ratio"] = round(float(self.voiced[m].mean()), 3) if m.any() else None
        out["f0_micro_var_pct"] = round(float(np.median(mv)), 3) if mv.size >= 5 else None
        bws = [b["bw_hz"] for b in self.bw if t0 - 0.25 <= b["t"] < t1 + 0.25]
        out["bandwidth_hz"] = round(float(np.median(bws)), 0) if bws else None
        me = (self.t_e >= t0) & (self.t_e < t1)
        out["digital_silence_ratio"] = round(float(self.digital_silence_frames[me].mean()), 3) if me.any() else None
        out["speech_ratio"] = self.speech_ratio(t0, t1)
        return out

    def speech_ratio(self, t0, t1):
        """구간에서 쉼(최대 에너지 −40 dB 미만)이 아닌 프레임 비율. 근거가 말소리에 있는지 쉼에 있는지 판단용."""
        me = (self.t_e >= t0) & (self.t_e < t1)
        return round(float(1.0 - self.silence_frames[me].mean()), 3) if me.any() else None

    def silence_regions(self, min_len=0.05):
        regs, start = [], None
        for t, ds in zip(self.t_e, self.digital_silence_frames):
            if ds and start is None:
                start = t
            elif not ds and start is not None:
                if t - start >= min_len:
                    regs.append([round(float(start), 3), round(float(t), 3)])
                start = None
        if start is not None and self.t_e[-1] - start >= min_len:
            regs.append([round(float(start), 3), round(float(self.t_e[-1]), 3)])
        return regs

    def cues(self):
        H = config.HEURISTICS
        ref = self.ref
        cues = []

        # 1) F0 미세변동 (지나치게 매끈한 피치)
        mv = micro_f0_variation(self.t_f0, self.f0, self.voiced)
        if mv.size >= 20:
            v = float(np.median(mv))
            pct = _percentile_note(ref, "f0_micro_var_pct", v)
            sus = (pct is not None and pct < 5) or (pct is None and v < H["f0_micro_var_pct_low"])
            cues.append(dict(id="f0_micro", name="F0 미세변동 (프레임 jitter 근사)", value=round(v, 3), unit="%",
                             flag="suspicious" if sus else "normal", ref_percentile=pct,
                             reference=f"< {H['f0_micro_var_pct_low']}% 이면 의심 (휴리스틱)" if pct is None else "실제 음성 분포 대비 백분위",
                             detail="사람 성대는 주기마다 미세하게 흔들림. TTS·변조 음성은 피치가 과도하게 매끈한 경우가 있음."))
        else:
            cues.append(dict(id="f0_micro", name="F0 미세변동 (프레임 jitter 근사)", value=None, unit="%",
                             flag="n/a", detail="유성음 구간이 짧아 측정 불가"))

        # 2) F0 범위 (단조로움)
        f0v = self.f0[~np.isnan(self.f0)]
        if f0v.size >= 20:
            lo, hi = np.percentile(f0v, [5, 95])
            st = float(12 * np.log2(hi / lo))
            pct = _percentile_note(ref, "f0_range_st", st)
            sus = (pct is not None and pct < 5) or (pct is None and st < H["f0_range_st_low"])
            cues.append(dict(id="f0_range", name="억양 범위 (F0 5–95%)", value=round(st, 2), unit="semitone",
                             flag="suspicious" if sus else "normal", ref_percentile=pct,
                             extra={"f0_median_hz": round(float(np.median(f0v)), 1)},
                             reference=f"< {H['f0_range_st_low']} st 이면 단조 (휴리스틱)" if pct is None else "실제 음성 분포 대비 백분위",
                             detail="억양 폭이 매우 좁으면 합성/변조 가능성. 단, 낭독·짧은 발화도 좁을 수 있음."))

        # 3) 디지털 무음
        sil = self.silence_frames
        if sil.size and sil.mean() > 0.05:
            ds_ratio = float(self.digital_silence_frames[sil].mean())
            floor = max(-120.0, float(np.median(self.e_db[sil])))
            sus = ds_ratio > H["digital_silence_ratio_high"]
            cues.append(dict(id="digital_silence", name="무음 구간의 디지털 무음 비율", value=round(ds_ratio, 3), unit="ratio",
                             flag="suspicious" if sus else "normal",
                             extra={"noise_floor_dbfs": round(floor, 1)},
                             reference=f"> {H['digital_silence_ratio_high']} 이면 의심 (휴리스틱)",
                             detail="실제 녹음의 쉼 구간에는 방 잡음이 남음. −90 dBFS 미만의 완전한 무음은 합성·편집 흔적일 수 있음."))
        else:
            cues.append(dict(id="digital_silence", name="무음 구간의 디지털 무음 비율", value=None, unit="ratio",
                             flag="n/a", detail="쉼 구간이 거의 없어 측정 불가"))

        # 4) 스펙트럼 절벽 (대역 제한 → 저 샘플레이트 생성 후 업샘플링/코덱)
        if self.cliff_slope is not None:
            nyq = self.sr / 2
            sus = self.cliff_slope > H["bw_cliff_db_per_khz"] and self.cliff_hz < 0.9 * nyq
            cues.append(dict(id="spectral_cliff", name="고역 스펙트럼 절벽", value=round(self.cliff_slope, 1), unit="dB/kHz",
                             flag="suspicious" if sus else "normal",
                             extra={"cliff_hz": round(self.cliff_hz, 0), "file_sr": self.sr},
                             reference=f"> {H['bw_cliff_db_per_khz']} dB/kHz 이고 나이퀴스트({nyq/1000:.1f} kHz)보다 낮은 위치면 의심",
                             detail="자연 음성의 고역은 완만히 감쇠. 특정 주파수에서 벽처럼 끊기면 낮은 샘플레이트로 생성 후 업샘플링됐거나 코덱(통화·메신저) 압축 흔적."))

        # 5) 구간별 대역폭 불일치 (부분 합성/짜깁기)
        if len(self.bw) >= 3:
            vals = np.array([b["bw_hz"] for b in self.bw])
            jump = float((np.percentile(vals, 95) - np.percentile(vals, 5)) / 1000)
            sus = jump > H["bw_jump_khz"]
            cues.append(dict(id="bw_consistency", name="구간별 유효대역폭 편차", value=round(jump, 2), unit="kHz",
                             flag="suspicious" if sus else "normal",
                             extra={"bw_min_khz": round(float(vals.min()) / 1000, 2), "bw_max_khz": round(float(vals.max()) / 1000, 2)},
                             reference=f"> {H['bw_jump_khz']} kHz 이면 의심 (휴리스틱)",
                             detail="한 파일 안에서 대역폭이 크게 바뀌면 서로 다른 출처의 음성을 이어붙였을(부분 딥페이크) 가능성."))
        return cues

    def tracks(self):
        step = 2  # 20 ms 간격으로 전송
        f0 = self.f0[::step]
        return {
            "f0": {"t": np.round(self.t_f0[::step], 3).tolist(),
                   "hz": [None if np.isnan(v) else round(float(v), 1) for v in f0]},
            "bandwidth": self.bw,
            "digital_silence": self.silence_regions(),
        }
