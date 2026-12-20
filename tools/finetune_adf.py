"""AntiDeepfake(MMS-300M) 추가 학습 — 최신 한국어 TTS 를 놓치는 문제를 줄이고, 기존 성능이 유지되는지 잰다.

학습 데이터 (평가 데이터와 겹치지 않게 고름):
  가짜: MLAAD 한국어 (data/_dl/mlaad) 중 한국어 벤치마크에 쓴 문장 제외
  진짜: Zeroth-Korean 학습 샤드 중 벤치마크 화자 제외
  복습: In-the-Wild 중 평가 3,702개를 뺀 나머지 (영어 성능을 잊지 않도록)
일반화 확인: --holdout 으로 한 계열(예: MOSS)을 학습에서 빼고, 그 계열을 처음 보는 생성기로 평가.

  python -m tools.finetune_adf train --name ft_hold_moss --holdout MOSS
  python -m tools.finetune_adf eval  --name ft_hold_moss      # 한국어 벤치마크 + In-the-Wild
6 GB GPU 를 위해: CNN·앞쪽 인코더 층은 고정, 위쪽 층만 학습, fp16 + gradient checkpointing.
"""
import argparse
import csv
import glob
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from server import config  # noqa: E402
from server.detector import layer_norm, pad_fixed  # noqa: E402

SR = 16000
L = 64000
OUT = os.path.join("models", "ft")
HARD = ("Fish-S2-Pro", "VoxCPM2", "Qwen3-TTS", "MOSS-TTS")


def _bench_exclusions():
    from tools.bench_ko import read_manifest
    rows = read_manifest("data/bench_ko/manifest.csv")
    spk = {r["speaker"].replace("zeroth_", "") for r in rows if r["source"] == "zeroth"}
    texts = {os.path.basename(r["path"])[:-4] for r in rows if r["source"] == "mlaad"}
    return spk, texts


def build_lists(holdout="", n_real=None, n_replay=1500, seed=0):
    """[(path_or_key, label, group)] 학습 목록. label 1 = 가짜."""
    rng = random.Random(seed)
    spk, texts = _bench_exclusions()
    fakes = []
    for p in glob.glob("data/_dl/mlaad/fake/ko/*/*.wav"):
        g = p.replace("\\", "/").split("/")[-2]
        if os.path.basename(p)[:-4] in texts or (holdout and g.startswith(holdout)):
            continue
        fakes.append((p, 1, g))
    reals = []
    for p in sorted(glob.glob("data/ft/zeroth/*.wav")):
        if os.path.basename(p).split("_")[0] not in spk:
            reals.append((p, 0, "zeroth"))
    rng.shuffle(reals)
    reals = reals[: n_real or len(fakes)]
    # 복습용 In-the-Wild (평가 3,702개 제외)
    replay = []
    meta = "data/release_in_the_wild/meta.csv"
    if os.path.exists(meta):
        with open("incoming/eval/eval_1gb/selected_manifest.csv", encoding="utf-8-sig") as f:
            ev = {r["file_id"] for r in csv.DictReader(f)}
        with open(meta, encoding="utf-8-sig") as f:
            itw = [(os.path.join("data/release_in_the_wild", r["file"]), int(r["label"] == "spoof"), "itw")
                   for r in csv.DictReader(f) if r["file"] not in ev]
        rng.shuffle(itw)
        replay = itw[:n_replay]
    out = fakes + reals + replay
    rng.shuffle(out)
    return out


def extract_zeroth(shards, out_dir="data/ft/zeroth"):
    """Zeroth parquet → 16 kHz wav (파일명: 화자_발화id.wav)."""
    import pyarrow.parquet as pq
    import soundfile as sf
    from server.audio_io import load_audio, resample
    os.makedirs(out_dir, exist_ok=True)
    n = 0
    for pth in shards:
        for r in pq.read_table(pth, columns=["id", "speaker_id", "audio"]).to_pylist():
            p = os.path.join(out_dir, f"{r['speaker_id']}_{r['id']}.wav")
            if not os.path.exists(p):
                y, sr = load_audio(r["audio"]["bytes"], "x.flac")
                sf.write(p, resample(y, sr, SR), SR, subtype="PCM_16")
            n += 1
    print("zeroth wav", n)


def _load(path):
    import soundfile as sf
    from server.audio_io import resample
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    return resample(y.mean(axis=1), sr, SR)


def _augment(y, rng):
    """통화 코덱 증강 (30%): 진짜·가짜 모두에 걸어 코덱 자체를 단서로 배우지 않게."""
    if rng.random() < 0.3:
        from tools.bench_make import CODECS
        y = CODECS[rng.choice(["g711", "opus12k"])](y, np.random.default_rng(rng.randrange(1 << 30)))
    return y


def sample(item, rng, train=True):
    y = _load(item[0])
    if train:
        y = _augment(y, rng)
    y = layer_norm(y)  # 서버와 같이 파일 전체 정규화 후 자르기
    if len(y) > L:
        s = rng.randrange(len(y) - L + 1) if train else 0
        y = y[s:s + L]
    return pad_fixed(y, L, "zero")


class TorchDetector:
    """추가 학습한 모델을 서버 탐지기 자리에 끼워 넣어 같은 평가 도구로 잰다."""
    input_norm = "layer_norm"
    fixed_len = L

    def __init__(self, path=None, device="cuda", batch=8):
        import torch
        from tools.adf_torch import build
        self.torch = torch
        self.model, self.head = build(device, path)
        self.model.eval()
        self.head.eval()
        self.device, self.batch = device, batch
        self.names = [os.path.basename(path) if path else "AntiDeepfake (torch)"]

    def prepare(self, y16):
        return layer_norm(y16)

    def info(self):
        return [{"name": self.names[0], "fixed_len": L, "input_norm": "layer_norm"}]

    def predict_per_model(self, wavs):
        torch = self.torch
        from tools.adf_torch import logits
        out = []
        for i in range(0, len(wavs), self.batch):
            x = np.stack([pad_fixed(w, L) for w in wavs[i:i + self.batch]])
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
                lg = logits(self.model, self.head, torch.from_numpy(x).to(self.device)).float()
            out.append(1 - torch.softmax(lg, -1)[:, 1].cpu().numpy())
        return {self.names[0]: np.concatenate(out)}

    def predict(self, wavs):
        return self.predict_per_model(wavs)[self.names[0]]


def train(a):
    import torch
    from tools.adf_torch import build, logits, save
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    items = build_lists(a.holdout, seed=a.seed)
    by = {}
    for it in items:
        by[it[2]] = by.get(it[2], 0) + 1
    print("학습 목록", len(items), dict(sorted(by.items())), flush=True)

    model, head = build("cuda")
    for p in model.parameters():
        p.requires_grad = False
    n_layers = len(model.encoder.layers)
    train_layers = list(model.encoder.layers[n_layers - a.train_layers:])
    params = [p for m in train_layers for p in m.parameters()] + list(model.encoder.layer_norm.parameters())
    for p in params:
        p.requires_grad = True
    model.gradient_checkpointing_enable()
    model.train()
    model.config.apply_spec_augment = False
    opt = torch.optim.AdamW([{"params": params, "lr": a.lr},
                             {"params": head.parameters(), "lr": a.lr * 10}], weight_decay=0.01)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[a.lr, a.lr * 10], total_steps=a.steps, pct_start=0.1)
    scaler = torch.amp.GradScaler("cuda")
    # 클래스 균형: 진짜·가짜를 반씩 뽑는다
    pos = [it for it in items if it[1] == 1]
    neg = [it for it in items if it[1] == 0]
    t0, run = time.time(), []
    for step in range(1, a.steps + 1):
        batch = [rng.choice(pos) for _ in range(a.batch // 2)] + [rng.choice(neg) for _ in range(a.batch - a.batch // 2)]
        x = torch.from_numpy(np.stack([sample(it, rng) for it in batch])).cuda()
        # 정답: index 1 = bona fide → 진짜(label 0)면 1
        y = torch.tensor([1 - it[1] for it in batch]).cuda()
        with torch.autocast("cuda", dtype=torch.float16):
            loss = torch.nn.functional.cross_entropy(logits(model, head, x).float(), y)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params + list(head.parameters()), 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        run.append(loss.item())
        if step % 50 == 0:
            print(f"step {step}/{a.steps} loss {np.mean(run[-50:]):.4f} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(OUT, exist_ok=True)
    path = os.path.join(OUT, f"{a.name}.safetensors")
    save(model, head, path)
    print("saved", path)


def evaluate(a):
    from server import detector
    from tools import bench_ko, eval_detector
    path = os.path.join(OUT, f"{a.name}.safetensors") if a.name != "base" else None
    detector._detector = TorchDetector(path)
    rdir = os.path.join("data", "bench_ko", "results", "ft")
    os.makedirs(rdir, exist_ok=True)
    bench_ko.main(["eval", "--manifest", "data/bench_ko/manifest.csv", "--out", os.path.join(rdir, f"{a.name}_ko.csv"),
                   "--source", "zeroth,mlaad,sapi,partial,modified", "--batch", "16"])
    if a.itw:
        eval_detector.main(["--audio-dir", "data/release_in_the_wild", "--meta", "data/release_in_the_wild/meta.csv",
                            "--manifest", "incoming/eval/eval_1gb/selected_manifest.csv",
                            "--out", os.path.join(rdir, f"{a.name}_itw.csv")])


def compare(a):
    """원본(base)과 추가 학습 모델들을 한 표로: 진짜 오탐, 생성기별 놓침, 부분·변조 놓침, In-the-Wild EER."""
    from tools.bench_ko import eer
    rdir = os.path.join("data", "bench_ko", "results", "ft")

    def load(p):
        with open(p, encoding="utf-8") as f:
            return list(csv.DictReader(f))

    names = a.names
    rows = {n: load(os.path.join(rdir, f"{n}_ko.csv")) for n in names}
    gens = sorted({r["generator"] for r in rows[names[0]] if r["source"] == "mlaad"})
    pm = lambda rs: np.array([float(r["p_mean"]) for r in rs])  # noqa: E731
    lines = [f"{'':<34}" + "".join(f"{n[:14]:>15}" for n in names)]

    def add(label, fn):
        lines.append(f"{label:<34}" + "".join(f"{fn(rows[n]):>15}" for n in names))

    for ch in ("clean", "g711", "opus12k", "opus12k_loss5"):
        add(f"진짜 오탐 % ({ch})", lambda rs, ch=ch: f"{np.mean(pm([r for r in rs if r['voice_label'] == 'real' and r['channel'] == ch]) >= .5) * 100:.1f}")
    for g in gens:
        def f(rs, g=g):
            real = pm([r for r in rs if r["voice_label"] == "real" and r["channel"] == "clean"])
            v = pm([r for r in rs if r["generator"] == g and r["source"] == "mlaad"])
            return f"{np.mean(v < .5) * 100:.0f} / {eer(np.r_[np.zeros(len(real)), np.ones(len(v))], np.r_[real, v]) * 100:.1f}"
        mark = " *" if g.startswith(HARD) else ""
        add(f"놓침%/EER% {g[:24]}{mark}", f)
    add("부분 합성 놓침 % (clean)", lambda rs: f"{np.mean(pm([r for r in rs if r['voice_label'] == 'partial' and r['channel'] == 'clean']) < .5) * 100:.1f}")
    add("피치 변조 놓침 % (clean)", lambda rs: f"{np.mean(pm([r for r in rs if r['voice_label'] == 'modified' and r['channel'] == 'clean']) < .5) * 100:.1f}")
    add("Windows TTS 놓침 % (clean)", lambda rs: f"{np.mean(pm([r for r in rs if r['source'] == 'sapi' and r['channel'] == 'clean']) < .5) * 100:.1f}")

    def itw(n):
        p = os.path.join(rdir, f"{n}_itw.csv")
        if not os.path.exists(p):
            return "-"
        rs = load(p)
        y, s = np.array([int(r["label"]) for r in rs]), np.array([float(r["p_fake"]) for r in rs])
        return f"{eer(y, s) * 100:.2f}"
    lines.append(f"{'In-the-Wild EER % (영어)':<34}" + "".join(f"{itw(n):>15}" for n in names))
    print("\n".join(lines))
    print("* = 원본이 많이 놓친 생성기. 놓침/EER 은 원본 채널, 기준 0.5")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    z = sub.add_parser("zeroth")
    z.add_argument("--shards", nargs="+", required=True)
    t = sub.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--holdout", default="", help="이 이름으로 시작하는 생성기를 학습에서 뺌 (예: MOSS)")
    t.add_argument("--steps", type=int, default=1500)
    t.add_argument("--batch", type=int, default=8)
    t.add_argument("--lr", type=float, default=5e-6)
    t.add_argument("--train-layers", type=int, default=8)
    t.add_argument("--seed", type=int, default=0)
    e = sub.add_parser("eval")
    e.add_argument("--name", required=True, help="models/ft/<name>.safetensors, base = 원본")
    e.add_argument("--itw", action="store_true", help="In-the-Wild 3,702개도 (영어 성능 유지 확인)")
    c = sub.add_parser("compare")
    c.add_argument("names", nargs="+")
    a = p.parse_args(argv)
    if a.cmd == "compare":
        compare(a)
    elif a.cmd == "zeroth":
        extract_zeroth(a.shards)
    elif a.cmd == "train":
        train(a)
    else:
        evaluate(a)


if __name__ == "__main__":
    main()
