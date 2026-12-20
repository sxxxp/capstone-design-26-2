"""라벨이 있는 음성 폴더로 현재 탐지기 설정의 EER 을 잰다 (학습 아님, 추론만).

서버와 같은 경로를 쓴다: 16 kHz 리샘플 → detector.prepare(정규화) → local_windows → 창 평균 P(fake).
설정은 서버와 같은 환경변수(ONNX_MODELS, DETECTOR_INPUT_NORM, DETECTOR_PAD …)로 바꾼다.

  python -m tools.eval_detector --audio-dir data/release_in_the_wild \
      --meta data/release_in_the_wild/meta.csv --manifest incoming/eval/eval_1gb/selected_manifest.csv \
      --out data/eval/antideepfake.csv

meta CSV: file, label 열 (label: bona-fide/bonafide/real → 진짜, spoof/fake → 가짜).
manifest CSV(선택): file_id 열에 평가할 파일 목록.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server import config  # noqa: E402
from server.attribution import local_windows  # noqa: E402
from server.audio_io import resample  # noqa: E402
from server.detector import get_detector  # noqa: E402

REAL = {"bona-fide", "bonafide", "bona_fide", "real", "genuine", "0"}
FAKE = {"spoof", "fake", "synthetic", "1"}


def eer(y, s):
    """EER(오탐률과 미탐률이 같아지는 점). y: 1=가짜, s: 클수록 가짜."""
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tp = np.cumsum(y) / max(1, y.sum())
    fp = np.cumsum(1 - y) / max(1, (1 - y).sum())
    fnr = 1 - tp
    i = int(np.argmin(np.abs(fp - fnr)))
    return float((fp[i] + fnr[i]) / 2)


def load_labels(path):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            lab = r["label"].strip().lower()
            if lab in REAL or lab in FAKE:
                out[os.path.basename(r["file"]).lower()] = int(lab in FAKE)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--audio-dir", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--manifest")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out", help="파일별 점수 CSV")
    p.add_argument("--files-per-batch", type=int, default=32)
    a = p.parse_args(argv)

    labels = load_labels(a.meta)
    if a.manifest:
        with open(a.manifest, encoding="utf-8-sig", newline="") as f:
            files = [r["file_id"] for r in csv.DictReader(f)]
    else:
        files = sorted(f for f in os.listdir(a.audio_dir) if f.lower() in labels)
    files = [f for f in files if f.lower() in labels][: a.limit or None]

    det = get_detector()
    info = det.info()
    print("detector", [(i["name"], i.get("input_norm"), i.get("fixed_len")) for i in info],
          "pad", config.DETECTOR_PAD, "files", len(files), flush=True)

    scores, durs, t0 = [], [], time.time()
    for b in range(0, len(files), a.files_per_batch):
        crops, owner = [], []
        for j, f in enumerate(files[b:b + a.files_per_batch]):
            y, sr = sf.read(os.path.join(a.audio_dir, f), dtype="float32", always_2d=True)
            y16 = resample(y.mean(axis=1), sr, config.MODEL_SR)
            durs.append(len(y16) / config.MODEL_SR)
            c, _ = local_windows(det.prepare(y16), det)
            crops += c
            owner += [j] * len(c)
        p_win = det.predict(crops)
        owner = np.asarray(owner)
        scores += [float(p_win[owner == j].mean()) for j in range(owner.max() + 1)]
        if (b // a.files_per_batch) % 20 == 0:
            print(f"[{len(scores)}/{len(files)}] {time.time() - t0:.0f}s", flush=True)

    y = np.array([labels[f.lower()] for f in files])
    s, d = np.array(scores), np.array(durs)
    print(f"\nn={len(y)} (real {int((y == 0).sum())}, fake {int(y.sum())})")
    print(f"EER {eer(y, s):.2%}   @0.5: 진짜→가짜 {np.mean(s[y == 0] >= .5):.1%}, 가짜 놓침 {np.mean(s[y == 1] < .5):.1%}")
    for lo, hi in [(0, 2), (2, 4), (4, 1e9)]:
        m = (d >= lo) & (d < hi)
        if len(set(y[m])) == 2:
            print(f"  {lo}-{hi if hi < 1e9 else '∞'}s n={m.sum():5}  EER {eer(y[m], s[m]):.2%}")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "label", "duration", "p_fake"])
            w.writerows(zip(files, y, np.round(d, 3), np.round(s, 6)))
        print("wrote", a.out)


if __name__ == "__main__":
    main()
