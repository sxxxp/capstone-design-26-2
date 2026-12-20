"""STFT·멜 축 스펙트로그램 (화면 표시용)."""
import base64

import numpy as np
from scipy.signal import istft as _istft
from scipy.signal import stft as _stft


def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f, dtype=np.float64) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m, dtype=np.float64) / 2595.0) - 1.0)


def stft(y, sr, n_fft, hop):
    f, t, Z = _stft(y, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop,
                    boundary="zeros", padded=True)
    return f, t, Z


def istft(Z, sr, n_fft, hop, length):
    _, y = _istft(Z, fs=sr, window="hann", nperseg=n_fft, noverlap=n_fft - hop, boundary=True)
    y = y[:length]
    if len(y) < length:
        y = np.pad(y, (0, length - len(y)))
    return y.astype(np.float32)


def display_spectrogram(y, sr, n_rows=192, max_cols=900, dyn_range=80.0):
    """원본 샘플레이트 그대로 멜 간격 행으로 리샘플한 dB 스펙트로그램(uint8, row0=저역)."""
    n_fft = 2048 if sr >= 32000 else (1024 if sr >= 22050 else 512)
    hop = max(1, int(round(sr * 0.005)))
    f, _, Z = stft(y, sr, n_fft, hop)
    P = np.abs(Z) ** 2
    fmax = sr / 2.0
    edges_m = np.linspace(0.0, hz_to_mel(fmax), n_rows + 1)
    edges = mel_to_hz(edges_m)
    centers = mel_to_hz((edges_m[:-1] + edges_m[1:]) / 2.0)
    df = f[1] - f[0]
    rows = np.empty((n_rows, P.shape[1]))
    for r in range(n_rows):
        i0 = int(np.ceil(edges[r] / df))
        i1 = min(int(np.floor(edges[r + 1] / df)), len(f) - 1)
        if i1 >= i0:
            rows[r] = P[i0:i1 + 1].mean(axis=0)
        else:
            pos = centers[r] / df
            lo = min(int(pos), len(f) - 2)
            w = pos - lo
            rows[r] = P[lo] * (1 - w) + P[lo + 1] * w
    n_cols = rows.shape[1]
    if n_cols > max_cols:
        k = int(np.ceil(n_cols / max_cols))
        pad = (-n_cols) % k
        if pad:
            rows = np.pad(rows, ((0, 0), (0, pad)), mode="edge")
        rows = rows.reshape(n_rows, -1, k).mean(axis=2)
    S = 10.0 * np.log10(rows + 1e-20)
    top = float(S.max())
    lo = top - dyn_range
    img = ((np.clip(S, lo, top) - lo) / dyn_range * 255.0).astype(np.uint8)
    return {
        "sr": int(sr),
        "fmax": float(fmax),
        "duration": len(y) / float(sr),
        "n_rows": int(img.shape[0]),
        "n_cols": int(img.shape[1]),
        "row_hz": np.round(centers, 1).tolist(),
        "db_top": round(top, 1),
        "db_range": dyn_range,
        "data_b64": base64.b64encode(np.ascontiguousarray(img).tobytes()).decode("ascii"),
    }
