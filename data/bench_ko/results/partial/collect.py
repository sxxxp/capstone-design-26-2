"""부분 합성 판정 규칙 보정용: 창별 P(fake) + 대역 특징 수집 (일회성)."""
import csv, os, sys, time
import numpy as np
sys.path.insert(0, os.getcwd())
from tools.bench_ko import read_manifest, _load16, _done_ids, _append
from server.attribution import local_windows
from server.detector import get_detector
OUT = "data/bench_ko/results/partial/windows.csv"
F = ["id", "speaker", "voice_label", "channel", "generator", "spoof_segments", "duration", "p_windows", "hf68", "roll99"]
rows = [r for r in read_manifest("data/bench_ko/manifest.csv")
        if r["voice_label"] in ("real", "partial", "modified", "fake")
        and r["channel"] in ("clean", "g711", "opus12k", "opus12k_loss5") and r["source"] != "fss"]
done = _done_ids(OUT); todo = [r for r in rows if r["id"] not in done]
det = get_detector(); t0 = time.time(); print(len(rows), len(todo), flush=True)
for b in range(0, len(todo), 16):
    ch, crops, own, feats = todo[b:b+16], [], [], []
    for j, r in enumerate(ch):
        y = _load16(os.path.join("data/bench_ko", r["path"]))
        S = np.abs(np.fft.rfft(y[: len(y) // 512 * 512].reshape(-1, 512) * np.hanning(512), axis=1)) ** 2
        s = S.sum(0); f = np.fft.rfftfreq(512, 1 / 16000)
        feats.append((s[f >= 6000].sum() / s.sum(), f[np.searchsorted(np.cumsum(s) / s.sum(), .99)]))
        c, _ = local_windows(det.prepare(y), det); crops += c; own += [j] * len(c)
        r["duration"] = f"{len(y)/16000:.3f}"
    p = np.asarray(det.predict(crops)); own = np.asarray(own)
    _append(OUT, F, [{**{k: r[k] for k in F[:7]}, "p_windows": ";".join(f"{v:.4f}" for v in p[own == j]),
                      "hf68": f"{feats[j][0]:.5f}", "roll99": f"{feats[j][1]:.0f}"} for j, r in enumerate(ch)])
    if b % 320 == 0: print(b, f"{time.time()-t0:.0f}s", flush=True)
print("DONE")
