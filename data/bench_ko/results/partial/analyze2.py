import csv, collections, numpy as np
R = list(csv.DictReader(open("data/bench_ko/results/partial/windows.csv", encoding="utf-8")))
print(len(R), collections.Counter((r["channel"], r["voice_label"]) for r in R))
lg = lambda p: np.log(np.clip(p, 1e-6, 1-1e-6) / (1 - np.clip(p, 1e-6, 1-1e-6)))
for r in R:
    r["p"] = np.array([float(x) for x in r["p_windows"].split(";")])
    L = lg(r["p"]); r["max"] = r["p"].max(); r["mean"] = r["p"].mean()
    r["contrast"] = L.max() - np.median(L)
    r["lmed"] = np.median(L)
CH = ["clean", "g711", "opus12k", "opus12k_loss5"]
def show(name, flag):
    s = []
    for ch in CH:
        rv = [flag(r) for r in R if r["channel"] == ch and r["voice_label"] == "real"]
        pv = [flag(r) for r in R if r["channel"] == ch and r["voice_label"] == "partial" and r["mean"] < .5]
        np_ = sum(1 for r in R if r["channel"] == ch and r["voice_label"] == "partial")
        caught_mean = sum(1 for r in R if r["channel"] == ch and r["voice_label"] == "partial" and r["mean"] >= .5)
        s.append(f"{ch}: FP {100*np.mean(rv):4.1f} miss {100*(1-(caught_mean+sum(pv))/np_):4.1f}")
    print(f"{name:<34}", " | ".join(s))
# 기준: 전체 판정(p_mean>=0.5) 이 이미 잡은 것은 잡힌 것으로 침. 부분 판정은 p_mean<0.5 인 파일에만 적용
show("p_mean only", lambda r: r["mean"] >= .5)
for t in (.5, .8, .9, .95, .99):
    show(f"max>={t}", lambda r, t=t: r["mean"] >= .5 or r["max"] >= t)
for c in (2, 3, 4, 5, 6):
    show(f"max>=.5 & contrast>={c}", lambda r, c=c: r["mean"] >= .5 or (r["max"] >= .5 and r["contrast"] >= c))
for c in (3, 4, 5):
    for m in (-4, -5, -6):
        show(f"max>=.5 & con>={c} & lmed<={m}", lambda r, c=c, m=m: r["mean"] >= .5 or (r["max"] >= .5 and r["contrast"] >= c and r["lmed"] <= m))
print("real median-logit by channel:", {ch: round(float(np.median([r['lmed'] for r in R if r['channel']==ch and r['voice_label']=='real'])),2) for ch in CH})
print("partial median-logit by channel:", {ch: round(float(np.median([r['lmed'] for r in R if r['channel']==ch and r['voice_label']=='partial'])),2) for ch in CH})
