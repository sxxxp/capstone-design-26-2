"""실제(bonafide) 음성 폴더로 음향 단서의 기준 분포를 만든다 — 학습 아님, 통계만.

  python -m tools.calibrate /path/to/ASVspoof_bonafide_wavs --limit 500

생성된 server/reference_stats.json 이 있으면 단서 판정이 휴리스틱 대신
'실제 음성 분포 대비 백분위(<5% → 의심)'로 바뀐다.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server import config, forensics  # noqa: E402
from server.audio_io import load_audio, resample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--out", default=config.REFERENCE_STATS)
    a = ap.parse_args()
    files = []
    for ext in ("wav", "flac", "mp3", "ogg", "m4a"):
        files += glob.glob(os.path.join(a.folder, "**", f"*.{ext}"), recursive=True)
    files = sorted(files)[: a.limit]
    stats = {"f0_micro_var_pct": [], "f0_range_st": []}
    for i, p in enumerate(files):
        try:
            with open(p, "rb") as fh:
                y, sr = load_audio(fh.read(), p)
            fx = forensics.Forensics(y, sr, resample(y, sr, 16000))
            fx.ref = None
            for c in fx.cues():
                if c["value"] is None:
                    continue
                if c["id"] == "f0_micro":
                    stats["f0_micro_var_pct"].append(c["value"])
                elif c["id"] == "f0_range":
                    stats["f0_range_st"].append(c["value"])
        except Exception as e:
            print("skip", p, e)
        if i % 50 == 0:
            print(f"{i}/{len(files)}")
    with open(a.out, "w", encoding="utf-8") as fh:
        json.dump(stats, fh)
    for k, v in stats.items():
        if v:
            print(k, "n=", len(v), "p5=", np.percentile(v, 5), "median=", np.median(v))
    print("saved", a.out)


if __name__ == "__main__":
    main()
