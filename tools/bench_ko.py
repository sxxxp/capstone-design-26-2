"""한국어 음성 벤치마크: 목록(manifest) 형식, 평가, XAI 위치 정확도.

목록 CSV (data/bench_ko/manifest.csv, 경로는 목록 파일 기준 상대경로):
  id            고유 이름
  path          오디오 경로
  source        출처 (zeroth, mlaad, own, fss …)
  speaker       화자 (모르면 비움)
  voice_label   real | fake | partial | modified | unverified   (A축: 음성 진위)
                modified = 진짜 음성에 피치 변조 등 신호 변조 (generator 에 방식)
                unverified = 합성 여부를 모르는 실제 녹음 (금감원 공개 사기범 통화 등). 진짜 오탐률 계산에서 뺀다
  spoof_segments  partial 일 때 합성 구간 "1.20-2.05;3.00-3.40" (초)
  content_label phishing | normal | unknown (B축: 대화 내용)
  channel       clean | g711 | g722 | opus12k | opus12k_loss5 | real_call …  (C축)
  generator     합성기 이름 (real 이면 비움)
  parent        코덱·부분합성으로 만든 파생본이면 원본 id
  text          대본(있으면)
  duration      초
  note          자유 메모 (예: 공개 연도)

평가:
  python -m tools.bench_ko eval --manifest data/bench_ko/manifest.csv --out data/bench_ko/results/scores.csv
  python -m tools.bench_ko xai  --manifest data/bench_ko/manifest.csv --out data/bench_ko/results/xai.csv --limit 100
  python -m tools.bench_ko report --scores data/bench_ko/results/scores.csv [--xai data/bench_ko/results/xai.csv]

eval 은 서버와 같은 전처리(16 kHz → detector.prepare → 4 s 창)로 파일별 P(fake) 평균·최대를 낸다.
xai 는 partial 행에 occlusion 을 돌려, 기여도가 실제 합성 구간을 짚는지 잰다.
이미 점수가 있는 id 는 건너뛰므로 중단 후 다시 실행하면 이어서 돈다.
"""
import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server import config  # noqa: E402

FIELDS = ["id", "path", "source", "speaker", "voice_label", "spoof_segments", "content_label",
          "channel", "generator", "parent", "text", "duration", "note"]
VOICE = ("real", "fake", "partial", "modified", "unverified")


# ---------------------------------------------------------------- 목록 입출력

def read_manifest(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [dict(r) for r in csv.DictReader(f)]
    for r in rows:
        for k in FIELDS:
            r.setdefault(k, "")
        if r["voice_label"] not in VOICE:
            raise ValueError(f"{r['id']}: voice_label={r['voice_label']!r} ({'|'.join(VOICE)})")
        r["content_label"] = r["content_label"] or "unknown"
        r["channel"] = r["channel"] or "clean"
    return rows


def write_manifest(path, rows, append=False):
    """append=True 면 같은 id 는 새 행으로 바꾼다."""
    old = read_manifest(path) if append and os.path.exists(path) else []
    new_ids = {r["id"] for r in rows}
    out = [r for r in old if r["id"] not in new_ids] + list(rows)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in out:
            w.writerow({k: r.get(k, "") for k in FIELDS})
    return len(out)


def parse_segments(s):
    out = []
    for part in (s or "").split(";"):
        part = part.strip()
        if part:
            a, b = part.split("-")
            out.append((float(a), float(b)))
    return out


def format_segments(segs):
    return ";".join(f"{a:.2f}-{b:.2f}" for a, b in segs)


def overlap(a0, a1, segs):
    return sum(max(0.0, min(a1, b1) - max(a0, b0)) for b0, b1 in segs)


# ---------------------------------------------------------------- 지표

def eer(y, s):
    """EER. y: 1=가짜, s: 클수록 가짜. 한 쪽 클래스만 있으면 nan."""
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=np.float64)
    if y.size == 0 or y.min() == y.max():
        return float("nan")
    order = np.argsort(-s, kind="mergesort")
    y = y[order]
    tpr = np.cumsum(y) / y.sum()
    fpr = np.cumsum(1 - y) / (1 - y).sum()
    i = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return float((fpr[i] + 1 - tpr[i]) / 2)


def auc(y, s):
    """순위 AUC (동점은 0.5). 한 쪽 클래스만 있으면 nan."""
    y, s = np.asarray(y, dtype=int), np.asarray(s, dtype=np.float64)
    pos, neg = s[y == 1], s[y == 0]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    gt = (pos[:, None] > neg[None, :]).mean()
    eq = (pos[:, None] == neg[None, :]).mean()
    return float(gt + 0.5 * eq)


def xai_localization(time_edges, cell_score, segs, regions=()):
    """시간 셀 기여도가 실제 합성 구간을 짚는지.
    hit_top1: 가장 큰 셀이 합성 구간과 겹치는가 / chance: 무작위로 골랐을 때 겹칠 확률
    cell_auc: 셀 점수로 '합성 셀(절반 이상 겹침)'을 가려내는 AUC
    region_iou: 의심 영역(R1..Rk) 시간 합집합과 합성 구간의 IoU (영역이 없으면 0)"""
    cell_score = np.asarray(cell_score, dtype=np.float64)
    frac = np.array([overlap(a, b, segs) / max(b - a, 1e-9) for a, b in time_edges])
    touched = frac > 0
    top = int(np.argmax(cell_score))
    res = {
        "hit_top1": bool(touched[top]) and cell_score[top] > 0,
        "chance": float(touched.mean()),
        "cell_auc": auc(frac >= 0.5, cell_score),
        "spoof_cell_share": float(np.clip(cell_score, 0, None)[frac >= 0.5].sum()
                                  / max(np.clip(cell_score, 0, None).sum(), 1e-12)),
    }
    spans = sorted((float(r["t_start"]), float(r["t_end"])) for r in regions)
    merged = []
    for a, b in spans:
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    inter = sum(overlap(a, b, segs) for a, b in merged)
    union = sum(b - a for a, b in merged) + sum(b - a for a, b in segs) - inter
    res["region_iou"] = inter / union if union > 0 else 0.0
    return res


# ---------------------------------------------------------------- 실행

def _load16(path):
    import soundfile as sf
    from server.audio_io import resample
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(y.mean(axis=1), sr, config.MODEL_SR)


def _done_ids(out):
    if not os.path.exists(out):
        return set()
    with open(out, encoding="utf-8", newline="") as f:
        return {r["id"] for r in csv.DictReader(f)}


def _append(out, fields, rows):
    new = not os.path.exists(out)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields)
        if new:
            w.writeheader()
        w.writerows(rows)


SCORE_FIELDS = ["id", "path", "source", "speaker", "voice_label", "spoof_segments", "content_label", "channel",
                "generator", "parent", "duration", "n_windows", "p_mean", "p_max", "win_auc"]


def cmd_eval(a):
    from server.attribution import local_windows
    from server.detector import get_detector

    rows = [r for r in read_manifest(a.manifest)
            if (not a.source or r["source"] in a.source.split(","))
            and (not a.channel or r["channel"] in a.channel.split(","))]
    base = os.path.dirname(os.path.abspath(a.manifest))
    done = _done_ids(a.out)
    todo = [r for r in rows if r["id"] not in done][: a.limit or None]
    det = get_detector()
    print("detector", [i["name"] for i in det.info()], "| 전체", len(rows), "남은", len(todo), flush=True)

    t0 = time.time()
    for b in range(0, len(todo), a.batch):
        chunk, crops, owner, spans = todo[b:b + a.batch], [], [], []
        for j, r in enumerate(chunk):
            y16 = _load16(os.path.join(base, r["path"]))
            r["duration"] = f"{len(y16) / config.MODEL_SR:.3f}"
            c, sp = local_windows(det.prepare(y16), det)
            crops += c
            owner += [j] * len(c)
            spans.append(sp)
        p = np.asarray(det.predict(crops), dtype=np.float64)
        owner = np.asarray(owner)
        out = []
        for j, r in enumerate(chunk):
            pj = p[owner == j]
            segs = parse_segments(r["spoof_segments"])
            # partial: 창 단위로 '합성 구간이 들어 있는 창'을 가려내는가
            wy = [overlap(s0, s1, segs) > 0 for s0, s1 in spans[j]] if segs else []
            out.append({**{k: r[k] for k in SCORE_FIELDS if k in r},
                        "n_windows": len(pj), "p_mean": f"{pj.mean():.6f}", "p_max": f"{pj.max():.6f}",
                        "win_auc": f"{auc(wy, pj):.4f}" if segs else ""})
        _append(a.out, SCORE_FIELDS, out)
        print(f"[{b + len(chunk)}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
    print("wrote", a.out)


XAI_FIELDS = ["id", "channel", "generator", "duration", "spoof_sec", "p_mean", "p_max", "regions_suppressed",
              "n_regions", "hit_top1", "chance", "cell_auc", "spoof_cell_share", "region_iou", "mode",
              "voice_label", "ti_max", "ti_top_share", "ti_peak_ratio"]


def peak_stats(time_importance):
    """시간 셀 기여도가 한 곳에 몰렸는지. ti_max: 최대 Δ / ti_top_share: 양(+) 합 중 최대 셀 비중 /
    ti_peak_ratio: 최대 셀 ÷ 나머지 셀 |Δ| 중앙값 (클수록 한 곳만 튐)."""
    ti = np.asarray(time_importance, dtype=np.float64)
    if ti.size == 0:
        return 0.0, 0.0, 0.0
    k = int(np.argmax(ti))
    pos = np.clip(ti, 0, None)
    rest = np.abs(np.delete(ti, k))
    return (float(ti[k]), float(pos[k] / max(pos.sum(), 1e-12)),
            float(ti[k] / max(np.median(rest) if rest.size else 0.0, 1e-3)))


def cmd_xai(a):
    from server.attribution import local_windows, occlusion_map, top_regions
    from server.detector import get_detector

    labels = a.labels.split(",")
    rows = [r for r in read_manifest(a.manifest) if r["voice_label"] in labels
            and (not a.channel or r["channel"] in a.channel.split(","))]
    base = os.path.dirname(os.path.abspath(a.manifest))
    done = _done_ids(a.out)
    todo = [r for r in rows if r["id"] not in done][: a.limit or None]
    det = get_detector()
    print(a.labels, len(rows), "남은", len(todo), flush=True)
    t0 = time.time()
    for i, r in enumerate(todo):
        y16 = _load16(os.path.join(base, r["path"]))
        y_det = det.prepare(y16)
        crops, _ = local_windows(y_det, det)
        p = np.asarray(det.predict(crops))
        if a.pmax_below is not None and p.max() >= a.pmax_below:
            continue
        occ = occlusion_map(y_det, det)
        segs = parse_segments(r["spoof_segments"])
        # 서버(pipeline.analyze_array)와 같은 규칙: 최대 창 P(fake) 가 기준 미만이면 영역을 비우되,
        # 한 시간 칸만 REGION_PEAK_MIN_DELTA 이상 튀면 그 칸과 겹치는 영역만 남긴다
        regions = top_regions(occ)
        suppressed = float(p.max()) < config.REGION_MIN_PFAKE
        if suppressed:
            ti = np.asarray(occ["time_importance"])
            k = int(np.argmax(ti))
            if occ["score"] == "logit" and ti[k] >= config.REGION_PEAK_MIN_DELTA:
                a0, a1 = occ["time_edges"][k]
                regions = [g for g in regions if g["t_start"] < a1 and g["t_end"] > a0]
                suppressed = not regions
            if suppressed:
                regions = []
        m = xai_localization(occ["time_edges"], occ["time_importance"], segs, regions)
        ti_max, ti_share, ti_ratio = peak_stats(occ["time_importance"])
        _append(a.out, XAI_FIELDS, [{
            "id": r["id"], "channel": r["channel"], "generator": r["generator"],
            "duration": f"{len(y16) / config.MODEL_SR:.3f}", "spoof_sec": f"{sum(b - a for a, b in segs):.2f}",
            "p_mean": f"{p.mean():.6f}", "p_max": f"{p.max():.6f}", "regions_suppressed": int(suppressed),
            "n_regions": len(regions), "hit_top1": int(m["hit_top1"]), "chance": f"{m['chance']:.4f}",
            "cell_auc": f"{m['cell_auc']:.4f}", "spoof_cell_share": f"{m['spoof_cell_share']:.4f}",
            "region_iou": f"{m['region_iou']:.4f}", "mode": occ["mode"], "voice_label": r["voice_label"],
            "ti_max": f"{ti_max:.4f}", "ti_top_share": f"{ti_share:.4f}", "ti_peak_ratio": f"{ti_ratio:.3f}"}])
        print(f"[{i + 1}/{len(todo)}] {r['id']} top1={int(m['hit_top1'])} auc={m['cell_auc']:.2f} "
              f"{time.time() - t0:.0f}s", flush=True)
    print("wrote", a.out)


# ---------------------------------------------------------------- 보고

def _read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def _pct(v):
    return "  -  " if v != v else f"{v * 100:5.1f}"


def detection_table(scores, key="p_mean", thr=0.5):
    """채널별: 진짜 vs 전체합성 / 진짜 vs 부분합성 EER, 0.5 기준 오탐·미탐."""
    lines = [f"[탐지] 점수={key}, 기준 {thr}  (%; 오탐=진짜를 가짜로, 미탐=가짜를 진짜로)",
             f"{'채널':<15}{'진짜':>6}{'가짜':>6}{'부분':>6}{'변조':>6} | {'EER 전체':>8}{'EER 부분':>9}{'EER 변조':>9} |"
             f"{'오탐':>7}{'미탐 전체':>9}{'미탐 부분':>9}{'미탐 변조':>9}"]
    out = {}
    for ch in sorted({r["channel"] for r in scores}):
        rs = [r for r in scores if r["channel"] == ch]
        s = {v: np.array([float(r[key]) for r in rs if r["voice_label"] == v]) for v in VOICE}
        e_f = eer(np.r_[np.zeros(len(s["real"])), np.ones(len(s["fake"]))], np.r_[s["real"], s["fake"]])
        e_p = eer(np.r_[np.zeros(len(s["real"])), np.ones(len(s["partial"]))], np.r_[s["real"], s["partial"]])
        e_m = eer(np.r_[np.zeros(len(s["real"])), np.ones(len(s["modified"]))], np.r_[s["real"], s["modified"]])
        rate = lambda v, hi: float(np.mean(v >= thr) if hi else np.mean(v < thr)) if len(v) else float("nan")  # noqa: E731
        frr, mf, mp, mm = rate(s["real"], 1), rate(s["fake"], 0), rate(s["partial"], 0), rate(s["modified"], 0)
        if not (len(s["real"]) + len(s["fake"]) + len(s["partial"]) + len(s["modified"])):
            continue
        out[ch] = dict(eer_fake=e_f, eer_partial=e_p, eer_modified=e_m, frr=frr, miss_fake=mf, miss_partial=mp,
                       miss_modified=mm)
        lines.append(f"{ch:<15}{len(s['real']):>6}{len(s['fake']):>6}{len(s['partial']):>6}{len(s['modified']):>6} | "
                     f"{_pct(e_f):>8}{_pct(e_p):>9}{_pct(e_m):>9} |{_pct(frr):>7}{_pct(mf):>9}{_pct(mp):>9}{_pct(mm):>9}")
    return lines, out


def group_rate_table(scores, by, label, title, key="p_mean", thr=0.5, positive=True):
    lines = [title]
    rs = [r for r in scores if r["voice_label"] == label]
    for g in sorted({r[by] or "-" for r in rs}):
        v = np.array([float(r[key]) for r in rs if (r[by] or "-") == g])
        rate = np.mean(v >= thr) if positive else np.mean(v < thr)
        lines.append(f"  {g:<44} n={len(v):5}  {_pct(float(rate))}%")
    return lines


def xai_table(xai):
    xai = [r for r in xai if r.get("voice_label", "partial") in ("", "partial")]
    lines = ["[XAI 위치] partial 만. 무작위 기준(chance)과 비교해야 의미가 있음"]
    for ch in sorted({r["channel"] for r in xai}) + ["(전체)"]:
        rs = xai if ch == "(전체)" else [r for r in xai if r["channel"] == ch]
        f = lambda k: np.array([float(r[k]) for r in rs])  # noqa: E731
        au = f("cell_auc")
        lines.append(f"  {ch:<14} n={len(rs):4}  가장 강한 셀 적중 {_pct(f('hit_top1').mean())}% "
                     f"(무작위 {_pct(f('chance').mean())}%)  셀 AUC {np.nanmean(au):.3f}  "
                     f"합성 셀 기여 비중 {_pct(f('spoof_cell_share').mean())}%  영역 IoU {f('region_iou').mean():.3f}  "
                     f"영역 숨김 {int(f('regions_suppressed').sum())}")
    return lines


def unverified_table(scores, by="note"):
    """합성 여부를 모르는 실제 녹음: 정답이 없으므로 '가짜로 본 비율'만 그룹별로 보여 준다."""
    rs = [r for r in scores if r["voice_label"] == "unverified"]
    if not rs:
        return []
    lines = ["[검증 안 된 실제 녹음] 가짜로 본 비율(%). 오탐인지 실제 변조인지는 들어 보고 판단해야 함"]
    for g in sorted({r[by] or "-" for r in rs}):
        v = [r for r in rs if (r[by] or "-") == g]
        pm, px = (np.array([float(r[k]) for r in v]) for k in ("p_mean", "p_max"))
        lines.append(f"  {v[0]['source']} {g:<10} n={len(v):4}  p_mean≥0.5 {_pct(float(np.mean(pm >= .5)))}%  "
                     f"p_max≥0.5 {_pct(float(np.mean(px >= .5)))}%  p_mean 중앙값 {np.median(pm):.3f}")
    top = sorted(rs, key=lambda r: -float(r["p_mean"]))[:10]
    lines.append("  점수 상위 10개 (들어 볼 후보):")
    lines += [f"    {r['p_mean']:>9}  {r['id']}  {r.get('parent', '')}" for r in top]
    return lines


def modified_table(scores):
    """변조본과 그 원본(parent)의 점수 비교: 변조가 점수를 얼마나 올리는가."""
    by_id = {r["id"]: r for r in scores}

    def original(r):
        """같은 채널의 변조 전 진짜 음성. 코덱 파생본의 parent 는 변조본(clean)이라 한 단계 더 올라간다."""
        p = by_id.get(r["parent"])
        if p is not None and p["voice_label"] == "modified":
            return by_id.get(f"{p['parent']}@{r['channel']}")
        return p

    rs = [r for r in scores if r["voice_label"] == "modified" and original(r) is not None]
    if not rs:
        return []
    lines = ["[신호 변조] 방식·채널별. 원본(진짜) 대비 p_mean 변화와 0.5 기준 검출률(%)"]
    for g in sorted({(r["generator"], r["channel"]) for r in rs}):
        v = [r for r in rs if (r["generator"], r["channel"]) == g]
        m = np.array([float(r["p_mean"]) for r in v])
        o = np.array([float(original(r)["p_mean"]) for r in v])
        lines.append(f"  {g[0]:<12}{g[1]:<15} n={len(v):4}  검출 {_pct(float(np.mean(m >= .5)))}%  "
                     f"원본 {_pct(float(np.mean(o >= .5)))}%  점수가 오른 비율 {_pct(float(np.mean(m > o)))}%")
    return lines


def cmd_report(a):
    scores = _read(a.scores)
    if a.manifest:  # 점수를 다시 계산하지 않고 최신 라벨을 반영
        man = {r["id"]: r for r in read_manifest(a.manifest)}
        for r in scores:
            m = man.get(r["id"])
            if m:
                r.update({k: m[k] for k in ("voice_label", "content_label", "generator", "parent", "note")})
            else:
                r.setdefault("note", "")
        scores = [r for r in scores if r["id"] in man]
    for r in scores:
        r.setdefault("note", "")
    lines = []
    for key in ("p_mean", "p_max"):
        lines += detection_table(scores, key)[0] + [""]
    clean = [r for r in scores if r["channel"] == "clean"]
    lines += group_rate_table(clean, "generator", "fake", "[합성기별 미탐률] 원본 채널 전체 합성, p_mean<0.5",
                              positive=False)
    lines += [""] + group_rate_table(scores, "content_label", "real",
                                     "[내용별 오탐률] 진짜 음성 전 채널, p_mean≥0.5 (피싱 내용이라 가짜로 보는지)")
    wa = [float(r["win_auc"]) for r in scores if r.get("win_auc") not in ("", None, "nan")]
    wa = [v for v in wa if v == v]
    if wa:
        lines += ["", f"[부분 합성 창 단위] 합성 구간이 든 창을 더 높게 보는 AUC 평균 {np.mean(wa):.3f} (n={len(wa)})"]
    for t in (modified_table(scores), unverified_table(scores)):
        if t:
            lines += [""] + t
    if a.xai and os.path.exists(a.xai):
        lines += [""] + xai_table(_read(a.xai))
    text = "\n".join(lines)
    print(text)
    if a.save:
        with open(a.save, "w", encoding="utf-8") as f:
            f.write(text + "\n")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval")
    e.add_argument("--manifest", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--limit", type=int, default=0)
    e.add_argument("--batch", type=int, default=32)
    e.add_argument("--source", default="", help="이 출처만 (쉼표로 여러 개)")
    e.add_argument("--channel", default="", help="이 채널만")
    x = sub.add_parser("xai")
    x.add_argument("--manifest", required=True)
    x.add_argument("--out", required=True)
    x.add_argument("--limit", type=int, default=0)
    x.add_argument("--labels", default="partial")
    x.add_argument("--channel", default="")
    x.add_argument("--pmax-below", type=float, default=None, help="최대 창 P(fake) 가 이 값 미만인 파일만")
    r = sub.add_parser("report")
    r.add_argument("--scores", required=True)
    r.add_argument("--xai")
    r.add_argument("--manifest", help="최신 라벨을 반영할 목록 (점수 재계산 없이)")
    r.add_argument("--save")
    a = p.parse_args(argv)
    {"eval": cmd_eval, "xai": cmd_xai, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
