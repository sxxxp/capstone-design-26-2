import csv, collections, numpy as np
R = list(csv.DictReader(open("data/bench_ko/results/partial/windows.csv", encoding="utf-8")))
print(collections.Counter((r["channel"], r["voice_label"]) for r in R))
for r in R: r["p"] = np.array([float(x) for x in r["p_windows"].split(";")])
def feats(p, k):
    if len(p) < k: return p.min()
    # 연속 k개 창의 최소값 중 최대 (지속성)
    return max(p[i:i+k].min() for i in range(len(p) - k + 1))
by = collections.defaultdict(list)
for r in R: by[r["channel"]].append(r)
for ch, v in by.items():
    print("==", ch, "hf68 real median %.4f" % np.median([float(r["hf68"]) for r in v if r["voice_label"] == "real"] or [0]),
          "roll99 %.0f" % np.median([float(r["roll99"]) for r in v if r["voice_label"] == "real"] or [0]))
    for name, f in (("max", lambda p: p.max()), ("run2", lambda p: feats(p, 2)), ("run3", lambda p: feats(p, 3)), ("run4", lambda p: feats(p, 4))):
        rv = np.array([f(r["p"]) for r in v if r["voice_label"] == "real"]); pv = np.array([f(r["p"]) for r in v if r["voice_label"] == "partial"])
        if len(rv) and len(pv):
            print(f"  {name}: th0.5 FP {100*(rv>=.5).mean():.1f} miss {100*(pv<.5).mean():.1f} | th0.9 FP {100*(rv>=.9).mean():.1f} miss {100*(pv<.9).mean():.1f}")
