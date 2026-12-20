import csv, numpy as np, zlib
R = list(csv.DictReader(open("data/bench_ko/results/partial/windows.csv", encoding="utf-8")))
lg = lambda p: np.log(np.clip(p, 1e-6, 1-1e-6) / (1 - np.clip(p, 1e-6, 1-1e-6)))
for r in R:
    p = np.array([float(x) for x in r["p_windows"].split(";")]); L = lg(p)
    r.update(mean=p.mean(), max=p.max(), con=L.max() - np.median(L), half=zlib.crc32(r["speaker"].encode()) % 2)
CH = ["clean", "g711", "opus12k", "opus12k_loss5"]
def stats(rule, half=None):
    out = {}
    for ch in CH:
        V = [r for r in R if r["channel"] == ch and (half is None or r["half"] == half)]
        re = [r for r in V if r["voice_label"] == "real"]; pa = [r for r in V if r["voice_label"] == "partial"]
        add = np.mean([r["mean"] < .5 and rule(r) for r in re]) * 100      # 부분 판정이 새로 만든 오판
        miss = np.mean([r["mean"] < .5 and not rule(r) for r in pa]) * 100
        out[ch] = (add, miss)
    return out
grid = [(t, c) for t in (.5, .7, .8, .9, .95) for c in (0, 3, 4, 5, 6, 7, 8)]
rule = lambda t, c: (lambda r: r["max"] >= t and r["con"] >= c)
best = []
for t, c in grid:
    s = stats(rule(t, c), 0)
    addall = np.mean([s[ch][0] for ch in CH]); miss = np.mean([s[ch][1] for ch in CH])
    best.append((addall, miss, t, c))
print("calib half (추가 오판 평균 ≤ 3%) 상위:")
for a, m, t, c in sorted([b for b in best if b[0] <= 3], key=lambda b: b[1])[:6]:
    print(f"  max>={t} con>={c}: 추가오판 {a:.1f} 놓침 {m:.1f}")
for t, c in [(.5, 0), (.5, 5), (.5, 6), (.8, 5), (.9, 0), (.95, 0)]:
    print(f"\n== max>={t} con>={c} (test half / all)")
    for half in (1, None):
        s = stats(rule(t, c), half)
        print("  ", "test" if half else "all ", " | ".join(f"{ch}: +FP {s[ch][0]:.1f} miss {s[ch][1]:.1f}" for ch in CH))
