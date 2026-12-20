"""한국어 벤치마크 데이터 만들기. 결과는 data/bench_ko/ 아래 오디오 + manifest.csv (형식은 tools/bench_ko.py).

  # 진짜: Zeroth-Korean (CC BY 4.0, Hugging Face parquet, 로그인 불필요)
  python -m tools.bench_make zeroth --parquet data/_dl/zeroth/data/test-00000-of-00001.parquet --per-speaker 20
  # 가짜: MLAAD 한국어 (Hugging Face 로그인 + 데이터셋 약관 동의 필요)
  python -m tools.bench_make mlaad --per-generator 100
  # 가짜: Windows 내장 한국어 TTS(Heami)로 진짜 음성과 같은 문장 읽기 (오프라인)
  python -m tools.bench_make sapi --limit 200
  # 직접 모은 파일 추가 (CSV 열: path, voice_label, content_label, channel, generator, speaker, spoof_segments, text)
  python -m tools.bench_make import --csv my_calls.csv --source own
  # 부분 합성: 진짜 발화의 한 구간을 가짜 음성으로 바꿔 끼움
  python -m tools.bench_make partial --n 200 --donor-source mlaad
  # 전화 채널: 코덱을 거친 파생본
  python -m tools.bench_make channel --codecs g711,opus12k --voice real,fake,partial
"""
import argparse
import io
import os
import random
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.bench_ko import format_segments, parse_segments, read_manifest, write_manifest  # noqa: E402

ROOT = "data/bench_ko"
SR = 16000


def _manifest(a):
    return os.path.join(a.root, "manifest.csv")


def _rows(a):
    m = _manifest(a)
    return read_manifest(m) if os.path.exists(m) else []


def _save(path, y, sr=SR):
    import soundfile as sf
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(y, -1, 1).astype(np.float32), sr, subtype="PCM_16")


def _load(path):
    import soundfile as sf
    from server.audio_io import resample
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(y.mean(axis=1), sr, SR)


def _row(**kw):
    r = {k: "" for k in ("id", "path", "source", "speaker", "voice_label", "spoof_segments", "content_label",
                         "channel", "generator", "parent", "text", "duration", "note")}
    r.update({k: ("" if v is None else str(v)) for k, v in kw.items()})
    r["channel"] = r["channel"] or "clean"
    r["content_label"] = r["content_label"] or "unknown"
    return r


def _rel(a, path):
    return os.path.relpath(path, a.root).replace("\\", "/")


# ---------------------------------------------------------------- 진짜: Zeroth

def cmd_zeroth(a):
    import pyarrow.parquet as pq
    from server.audio_io import load_audio, resample
    rng = random.Random(a.seed)
    out = []
    for pth in a.parquet:
        t = pq.read_table(pth, columns=["id", "speaker_id", "audio", "text"]).to_pylist()
        by = {}
        for r in t:
            by.setdefault(r["speaker_id"], []).append(r)
        for spk, rs in sorted(by.items()):
            for r in rng.sample(rs, min(a.per_speaker, len(rs))):
                y, sr = load_audio(r["audio"]["bytes"], "x.flac")
                y = resample(y, sr, SR)
                path = os.path.join(a.root, "audio", "zeroth", f"{r['id']}.wav")
                _save(path, y)
                out.append(_row(id=f"zeroth_{r['id']}", path=_rel(a, path), source="zeroth", speaker=f"zeroth_{spk}",
                                voice_label="real", content_label="normal", text=r["text"].strip(),
                                duration=f"{len(y) / SR:.3f}"))
    n = write_manifest(_manifest(a), out, append=True)
    print(f"zeroth +{len(out)} (목록 {n}개)")


# ---------------------------------------------------------------- 가짜: MLAAD 한국어

def cmd_mlaad(a):
    import huggingface_hub as h
    api = h.HfApi()
    rng = random.Random(a.seed)
    files = {}
    for f in api.list_repo_tree("mueller91/MLAAD", repo_type="dataset", path_in_repo="fake/ko", recursive=True):
        if getattr(f, "size", 0) and f.path.endswith(".wav"):
            files.setdefault(f.path.split("/")[2], []).append(f.path)
    out = []
    for gen, fs in sorted(files.items()):
        for p in rng.sample(sorted(fs), min(a.per_generator, len(fs))):
            try:
                local = h.hf_hub_download("mueller91/MLAAD", p, repo_type="dataset",
                                          local_dir=os.path.join("data", "_dl", "mlaad"))
            except Exception as e:  # 약관 미동의·미로그인
                sys.exit(f"MLAAD 다운로드 실패 ({type(e).__name__}). https://huggingface.co/datasets/mueller91/MLAAD "
                         f"에서 약관 동의 후 `hf auth login` 하세요.")
            y = _load(local)
            name = os.path.splitext(os.path.basename(p))[0]
            gid = "".join(c if c.isalnum() else "_" for c in gen)
            path = os.path.join(a.root, "audio", "mlaad", gid, f"{name}.wav")
            _save(path, y)
            out.append(_row(id=f"mlaad_{gid}_{name}", path=_rel(a, path), source="mlaad", voice_label="fake",
                            content_label="normal", generator=gen, duration=f"{len(y) / SR:.3f}"))
        print(gen, "ok", flush=True)
    n = write_manifest(_manifest(a), out, append=True)
    print(f"mlaad +{len(out)} (목록 {n}개)")


# ---------------------------------------------------------------- 가짜: Windows SAPI (Heami)

PS_SAPI = r"""
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$s.SelectVoice('{voice}')
Get-Content -Encoding UTF8 '{listfile}' | ForEach-Object {{
  $p = $_.Split("`t", 2)
  $s.SetOutputToWaveFile($p[0])
  $s.Speak($p[1])
}}
$s.SetOutputToNull()
"""


def cmd_sapi(a):
    reals = [r for r in _rows(a) if r["voice_label"] == "real" and r["text"] and r["channel"] == "clean"]
    reals = random.Random(a.seed).sample(reals, min(a.limit, len(reals)))
    gid = a.voice.replace(" ", "_")
    tmpdir = tempfile.mkdtemp()
    jobs = []
    for r in reals:
        path = os.path.abspath(os.path.join(a.root, "audio", "sapi", gid, f"{r['id']}.wav"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        jobs.append((r, path, os.path.join(tmpdir, f"{len(jobs)}.wav")))
    listfile = os.path.join(tmpdir, "list.txt")
    with open(listfile, "w", encoding="utf-8") as f:
        f.writelines(f"{tmp}\t{r['text']}\n" for r, _, tmp in jobs)
    script = os.path.join(tmpdir, "tts.ps1")
    with open(script, "w", encoding="utf-8-sig") as f:
        f.write(PS_SAPI.format(voice=a.voice, listfile=listfile))
    subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", script], check=True)
    out = []
    for r, path, tmp in jobs:
        y = _load(tmp)
        _save(path, y)
        out.append(_row(id=f"sapi_{r['id']}", path=_rel(a, path), source="sapi", speaker=gid, voice_label="fake",
                        content_label=r["content_label"], generator=a.voice, text=r["text"],
                        duration=f"{len(y) / SR:.3f}"))
    n = write_manifest(_manifest(a), out, append=True)
    print(f"sapi +{len(out)} (목록 {n}개)")


# ---------------------------------------------------------------- 직접 모은 파일

def cmd_import(a):
    import csv
    out = []
    with open(a.csv, encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            src = r["path"] if os.path.isabs(r["path"]) else os.path.join(os.path.dirname(os.path.abspath(a.csv)), r["path"])
            y = _load(src)
            name = os.path.splitext(os.path.basename(src))[0]
            path = os.path.join(a.root, "audio", a.source, f"{i:05d}_{name}.wav")
            _save(path, y)
            out.append(_row(id=f"{a.source}_{i:05d}", path=_rel(a, path), source=a.source,
                            speaker=r.get("speaker", ""), voice_label=r["voice_label"].strip(),
                            spoof_segments=r.get("spoof_segments", ""), content_label=r.get("content_label", ""),
                            channel=r.get("channel", ""), generator=r.get("generator", ""), text=r.get("text", ""),
                            duration=f"{len(y) / SR:.3f}"))
    n = write_manifest(_manifest(a), out, append=True)
    print(f"{a.source} +{len(out)} (목록 {n}개)")


# ---------------------------------------------------------------- 금감원 "그놈 목소리" (실제 통화 녹음 영상)

def call_chunks(y, sr=SR, skip_head=4.5, block=0.5, min_len=4.0, max_len=20.0):
    """영상 음성에서 '통화로 볼 수 있는 연속 구간'만 골라 (시작, 끝) 목록으로 돌려준다. 이어 붙이지 않는다.
    빼는 것: 앞 skip_head 초(금감원 영상 공통 로고·음악), 8 kHz 이상 에너지가 있는 블록(통화 녹음에는 없는
    대역 → 안내 멘트·효과음), 1 kHz 삐 소리(개인정보 가림), 거의 무음인 블록.
    max_len 보다 긴 구간은 가장 조용한 지점에서 자른다(자르기만, 잇지 않음)."""
    from scipy.signal import stft
    f, t, Z = stft(y, sr, nperseg=512, noverlap=192)
    P = np.abs(Z) ** 2 + 1e-14
    hop = t[1] - t[0]
    # 1 kHz 삐: 950–1050 Hz 피크가 0.25 s 이상 이어짐
    pk_hz = f[P.argmax(0)]
    tonal = 10 * np.log10(P.max(0) / np.median(P, 0)) > 25
    beep = tonal & (np.abs(pk_hz - 1000) <= 50)
    bad_frame = np.zeros(len(t), bool)
    i = 0
    while i < len(t):
        if beep[i]:
            j = i
            while j + 1 < len(t) and beep[j + 1]:
                j += 1
            if (j - i + 1) * hop >= 0.25:
                bad_frame[max(0, i - 5):j + 6] = True  # 앞뒤 0.1 s 여유
            i = j + 1
        else:
            i += 1
    lo = P[(f > 200) & (f < 3500)].sum(0)
    vhi = P[(f > 8000)].sum(0) if sr > 16000 else np.zeros(len(t))
    e = 10 * np.log10(P.sum(0))
    nb = int(round(block / hop))
    ok = np.zeros(len(t), bool)
    for s in range(0, len(t), nb):
        sl = slice(s, s + nb)
        wide = 10 * np.log10(vhi[sl].sum() / lo[sl].sum()) > -40 if sr > 16000 else False
        quiet = e[sl].max() < e.max() - 50
        ok[sl] = not (wide or quiet or t[s] < skip_head or bad_frame[sl].any())
    chunks, s = [], None
    for k in range(len(t) + 1):
        if k < len(t) and ok[k]:
            s = k if s is None else s
        elif s is not None:
            chunks.append((t[s], t[k - 1] + hop))
            s = None
    out = []
    for a, b in chunks:
        while b - a > max_len:
            # a+min_len .. a+max_len 사이 가장 조용한 프레임에서 자름
            i0, i1 = int((a + min_len) / hop), int((a + max_len) / hop)
            cut = t[i0 + int(np.argmin(e[i0:i1]))]
            out.append((a, cut))
            a = cut
        out.append((a, b))
    return [(float(a), float(b)) for a, b in out if b - a >= min_len]


def cmd_fss(a):
    import glob
    import json
    from server.audio_io import load_audio, resample
    out = []
    for p in sorted(glob.glob(os.path.join(a.dir, "*.m4a"))):
        vid = os.path.splitext(os.path.basename(p))[0]
        info = {}
        if os.path.exists(p[:-4] + ".info.json"):
            with open(p[:-4] + ".info.json", encoding="utf-8") as f:
                info = json.load(f)
        title = info.get("title", "")
        if a.title_filter and a.title_filter not in title:
            continue
        with open(p, "rb") as f:
            y, sr = load_audio(f.read(), p)
        y = y.astype(np.float32)
        y16 = resample(y, sr, SR)
        for k, (t0, t1) in enumerate(call_chunks(y, sr)):
            seg = y16[int(t0 * SR):int(t1 * SR)]
            path = os.path.join(a.root, "audio", "fss", f"{vid}_{k:02d}.wav")
            _save(path, seg)
            out.append(_row(id=f"fss_{vid}_{k:02d}", path=_rel(a, path), source="fss", speaker=f"fss_{vid}",
                            voice_label="unverified", content_label="phishing", channel="phone_youtube",
                            parent=f"youtube:{vid}@{t0:.2f}-{t1:.2f}", text=title,
                            duration=f"{len(seg) / SR:.3f}", note=info.get("upload_date", "")[:4]))
        print(vid, sum(r["speaker"] == f"fss_{vid}" for r in out), "조각", flush=True)
    n = write_manifest(_manifest(a), out, append=True)
    print(f"fss +{len(out)} (목록 {n}개)")


# ---------------------------------------------------------------- 신호 변조 (음성 변조기 흉내)

def pitch_shift(y, semitones):
    """위상 보코더 피치 이동(길이 유지). 포먼트도 같이 움직여 값싼 음성 변조기와 비슷한 소리."""
    import librosa
    return librosa.effects.pitch_shift(np.asarray(y, dtype=np.float32), sr=SR, n_steps=semitones).astype(np.float32)


MODS = {"pitch+4": lambda y: pitch_shift(y, 4), "pitch-4": lambda y: pitch_shift(y, -4),
        "pitch+2": lambda y: pitch_shift(y, 2), "pitch-2": lambda y: pitch_shift(y, -2)}


def cmd_modify(a):
    rows = _rows(a)
    reals = [r for r in rows if r["voice_label"] == "real" and r["channel"] == "clean"
             and (not a.source or r["source"] in a.source.split(","))]
    reals = random.Random(a.seed).sample(reals, min(a.limit, len(reals)))
    out = []
    for m in a.mods.split(","):
        for r in reals:
            y = MODS[m](_load(os.path.join(a.root, r["path"])))
            path = os.path.join(a.root, "audio", "modified", m, f"{r['id']}.wav")
            _save(path, y)
            out.append({**r, "id": f"{r['id']}~{m}", "path": _rel(a, path), "source": "modified",
                        "voice_label": "modified", "generator": m, "parent": r["id"]})
        print(m, len(reals), flush=True)
    n = write_manifest(_manifest(a), out, append=True)
    print(f"modified +{len(out)} (목록 {n}개)")


# ---------------------------------------------------------------- 부분 합성

def _frame_db(y, hop=320):
    n = len(y) // hop
    e = (y[: n * hop].reshape(n, hop) ** 2).mean(axis=1)
    return 10 * np.log10(e + 1e-12)


def splice(host, donor, seg_len, rng, fade=0.01):
    """host 의 말소리 사이 쉼에서 시작해 seg_len 초를 donor 의 말소리 구간으로 바꾼다.
    donor 음량을 바꿔 끼울 host 구간의 말소리 음량에 맞추고, 경계는 fade 초 크로스페이드.
    반환: (새 파형, (t0, t1))"""
    hop = 320
    L = int(seg_len * SR)
    if len(host) < L + 2 * SR // 2 or len(donor) < L:
        raise ValueError("too short")
    db = _frame_db(host, hop)
    quiet = np.where(db < db.max() - 30)[0] * hop
    lo, hi = SR // 4, len(host) - L - SR // 4
    cand = [s for s in quiet if lo <= s <= hi]
    s0 = int(rng.choice(cand)) if cand else int(rng.integers(lo, hi + 1))
    # donor: 에너지가 가장 큰 L 길이 구간
    ddb = _frame_db(donor, hop)
    k = max(1, L // hop)
    csum = np.convolve(10 ** (ddb / 10), np.ones(k), "valid")
    d0 = min(int(np.argmax(csum)) * hop, len(donor) - L)
    piece = donor[d0:d0 + L].astype(np.float64).copy()
    ref = host[max(0, s0 - SR // 2): s0 + L + SR // 2]
    ref_rms = np.sqrt(np.mean(ref[np.abs(ref) > 0.02 * np.abs(ref).max()] ** 2)) if ref.size else 0.05
    piece *= ref_rms / (np.sqrt(np.mean(piece[np.abs(piece) > 0.02 * np.abs(piece).max()] ** 2)) + 1e-9)
    nf = int(fade * SR)
    out = host.astype(np.float64).copy()
    w = np.ones(L)
    w[:nf] = np.linspace(0, 1, nf)
    w[-nf:] = np.linspace(1, 0, nf)
    out[s0:s0 + L] = out[s0:s0 + L] * (1 - w) + piece * w
    return out.astype(np.float32), (s0 / SR, (s0 + L) / SR)


def cmd_partial(a):
    rows = _rows(a)
    rng = np.random.default_rng(a.seed)
    hosts = [r for r in rows if r["voice_label"] == "real" and r["channel"] == "clean"
             and float(r["duration"] or 0) >= a.min_host]
    donors = [r for r in rows if r["voice_label"] == "fake" and r["channel"] == "clean"
              and (not a.donor_source or r["source"] in a.donor_source.split(","))]
    if not hosts or not donors:
        sys.exit(f"host {len(hosts)}개, donor {len(donors)}개 — 진짜와 가짜를 먼저 목록에 넣으세요.")
    out = []
    for i in rng.permutation(len(hosts))[: a.n]:
        h = hosts[i]
        d = donors[int(rng.integers(len(donors)))]
        seg = float(rng.uniform(a.seg_min, a.seg_max))
        try:
            y, (t0, t1) = splice(_load(os.path.join(a.root, h["path"])), _load(os.path.join(a.root, d["path"])),
                                 seg, rng)
        except ValueError:
            continue
        pid = f"partial_{h['id']}"
        path = os.path.join(a.root, "audio", "partial", f"{h['id']}.wav")
        _save(path, y)
        out.append(_row(id=pid, path=_rel(a, path), source="partial", speaker=h["speaker"], voice_label="partial",
                        spoof_segments=format_segments([(t0, t1)]), content_label=h["content_label"],
                        generator=d["generator"], parent=f"{h['id']}+{d['id']}", text=h["text"],
                        duration=f"{len(y) / SR:.3f}"))
    n = write_manifest(_manifest(a), out, append=True)
    print(f"partial +{len(out)} (목록 {n}개)")


# ---------------------------------------------------------------- 전화 채널

def _bandpass(y, sr, lo=300, hi=3400):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(6, [lo, hi], btype="band", fs=sr, output="sos"), y)


def g711(y):
    """8 kHz 전화 대역 + μ-law 8비트 (G.711)."""
    from server.audio_io import resample
    x = np.clip(_bandpass(resample(y, SR, 8000), 8000), -1, 1)
    mu = 255.0
    q = np.round((np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu) + 1) * 127.5) / 127.5 - 1
    x = np.sign(q) * np.expm1(np.abs(q) * np.log1p(mu)) / mu
    return resample(x.astype(np.float32), 8000, SR)


def av_roundtrip(y, codec, rate, bit_rate=None):
    """PyAV 로 인코드 → 디코드. 지연은 상호상관으로 맞춰 원래 길이로 자른다."""
    import av
    from server.audio_io import resample
    x = resample(y, SR, rate) if rate != SR else y
    x16 = (np.clip(x, -1, 1) * 32767).astype(np.int16)
    enc = av.CodecContext.create(codec, "w")
    enc.sample_rate = rate
    enc.layout = "mono"
    enc.format = "s16"
    if bit_rate:
        enc.bit_rate = bit_rate
    enc.open()
    fs = enc.frame_size or 1024
    packets = []
    for i in range(0, len(x16), fs):
        chunk = x16[i:i + fs]
        if len(chunk) < fs:
            chunk = np.pad(chunk, (0, fs - len(chunk)))
        fr = av.AudioFrame.from_ndarray(chunk[None, :], format="s16", layout="mono")
        fr.sample_rate = rate
        fr.pts = i
        packets += enc.encode(fr)
    packets += enc.encode(None)
    dec = av.CodecContext.create(enc.name if codec != "libopus" else "opus", "r")
    dec.sample_rate = rate
    dec.layout = "mono"
    if enc.extradata:
        dec.extradata = enc.extradata
    pcm = []
    for pk in packets:
        for fr in dec.decode(pk):
            a = fr.to_ndarray()
            a = a.astype(np.float32) / 32768.0 if a.dtype == np.int16 else a.astype(np.float32)
            pcm.append(a.reshape(-1, a.shape[-1])[0] if a.ndim > 1 and a.shape[0] == 1 else a.reshape(-1))
    z = np.concatenate(pcm) if pcm else np.zeros(1, np.float32)
    z = resample(z, dec.sample_rate or rate, SR) if (dec.sample_rate or rate) != SR else z
    # 코덱 지연 보정 (최대 50 ms)
    m = int(0.05 * SR)
    n = min(len(y), len(z) - m) if len(z) > m else 0
    if n > SR // 10:
        c = [np.dot(y[:n], z[k:k + n]) for k in range(m)]
        z = z[int(np.argmax(c)):]
    z = z[: len(y)]
    return np.pad(z, (0, len(y) - len(z))).astype(np.float32)


def packet_loss(y, rate, rng, frame=0.02):
    """frame 단위로 rate 비율만큼 무작위로 지운다(은닉 없음, 짧은 페이드)."""
    y = y.copy()
    n = int(frame * SR)
    g = np.zeros(n, dtype=np.float32)  # 가운데 0, 가장자리 16 샘플 페이드
    g[:16], g[-16:] = np.linspace(1, 0, 16), np.linspace(0, 1, 16)
    for i in range(0, len(y) - n, n):
        if rng.random() < rate:
            y[i:i + n] *= g
    return y


CODECS = {
    "g711": lambda y, rng: g711(y),
    "g722": lambda y, rng: av_roundtrip(y, "g722", 16000, 64000),
    "opus12k": lambda y, rng: av_roundtrip(y, "libopus", 16000, 12000),
    "opus12k_loss5": lambda y, rng: packet_loss(av_roundtrip(y, "libopus", 16000, 12000), 0.05, rng),
}


def cmd_channel(a):
    rows = _rows(a)
    voices = a.voice.split(",")
    base = [r for r in rows if r["channel"] == "clean" and r["voice_label"] in voices
            and (not a.source or r["source"] in a.source.split(","))]
    if a.limit:
        base = random.Random(a.seed).sample(base, min(a.limit, len(base)))
    rng = np.random.default_rng(a.seed)
    out = []
    for c in a.codecs.split(","):
        fn = CODECS[c]
        for r in base:
            y = fn(_load(os.path.join(a.root, r["path"])), rng)
            path = os.path.join(a.root, "audio", "channel", c, f"{r['id']}.wav")
            _save(path, y)
            out.append({**r, "id": f"{r['id']}@{c}", "path": _rel(a, path), "channel": c, "parent": r["id"]})
        print(c, len(base), flush=True)
    n = write_manifest(_manifest(a), out, append=True)
    print(f"channel +{len(out)} (목록 {n}개)")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default=ROOT)
    p.add_argument("--seed", type=int, default=0)
    sub = p.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zeroth")
    z.add_argument("--parquet", nargs="+", required=True)
    z.add_argument("--per-speaker", type=int, default=20)
    m = sub.add_parser("mlaad")
    m.add_argument("--per-generator", type=int, default=100)
    s = sub.add_parser("sapi")
    s.add_argument("--voice", default="Microsoft Heami Desktop")
    s.add_argument("--limit", type=int, default=200)
    i = sub.add_parser("import")
    i.add_argument("--csv", required=True)
    i.add_argument("--source", default="own")
    v = sub.add_parser("fss")
    v.add_argument("--dir", default="data/_dl/fss/raw")
    v.add_argument("--title-filter", default="상습범")
    d = sub.add_parser("modify")
    d.add_argument("--mods", default="pitch+4,pitch-4")
    d.add_argument("--source", default="zeroth")
    d.add_argument("--limit", type=int, default=150)
    q = sub.add_parser("partial")
    q.add_argument("--n", type=int, default=200)
    q.add_argument("--donor-source", default="")
    q.add_argument("--seg-min", type=float, default=0.6)
    q.add_argument("--seg-max", type=float, default=1.6)
    q.add_argument("--min-host", type=float, default=3.0)
    c = sub.add_parser("channel")
    c.add_argument("--codecs", default="g711,opus12k")
    c.add_argument("--voice", default="real,fake,partial,modified")
    c.add_argument("--source", default="")
    c.add_argument("--limit", type=int, default=0)
    a = p.parse_args(argv)
    {"zeroth": cmd_zeroth, "mlaad": cmd_mlaad, "sapi": cmd_sapi, "import": cmd_import, "fss": cmd_fss, "modify": cmd_modify,
     "partial": cmd_partial, "channel": cmd_channel}[a.cmd](a)


if __name__ == "__main__":
    main()
