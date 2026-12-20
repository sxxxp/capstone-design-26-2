"""AntiDeepfake(MMS-300M) 원본 체크포인트를 transformers Wav2Vec2 로 옮겨 싣는다 — 추가 학습용.

서버 추론은 계속 ONNX(server/detector.py)를 쓴다. 이 파일은 tools/finetune_adf.py 와 검증용.
원본은 fairseq Wav2Vec2 + 시간 평균 + Linear(1024→2) 이고, 출력 index 1 = bona fide (ONNX 와 같음).

  python -m tools.adf_torch --check   # ONNX 와 같은 로짓이 나오는지 확인
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

REPO = "nii-yamagishilab/mms-300m-anti-deepfake-nda"
LOCAL = os.path.join("models", "nii-mms-300m-anti-deepfake-nda")


def _map_key(k):
    """fairseq 이름 → transformers Wav2Vec2Model 이름. 학습 전용(양자화기 등)은 None."""
    k = k.replace("m_ssl.model.", "")
    if k.startswith(("quantizer.", "project_q.", "final_proj.")):
        return None
    rules = [
        (r"^feature_extractor\.conv_layers\.(\d+)\.0\.(weight|bias)$", r"feature_extractor.conv_layers.\1.conv.\2"),
        (r"^feature_extractor\.conv_layers\.(\d+)\.2\.1\.(weight|bias)$", r"feature_extractor.conv_layers.\1.layer_norm.\2"),
        (r"^post_extract_proj\.", "feature_projection.projection."),
        (r"^layer_norm\.", "feature_projection.layer_norm."),
        (r"^mask_emb$", "masked_spec_embed"),
        (r"^encoder\.pos_conv\.0\.bias$", "encoder.pos_conv_embed.conv.bias"),
        (r"^encoder\.pos_conv\.0\.weight_g$", "encoder.pos_conv_embed.conv.weight_g"),
        (r"^encoder\.pos_conv\.0\.weight_v$", "encoder.pos_conv_embed.conv.weight_v"),
        (r"^encoder\.layers\.(\d+)\.self_attn\.", r"encoder.layers.\1.attention."),
        (r"^encoder\.layers\.(\d+)\.self_attn_layer_norm\.", r"encoder.layers.\1.layer_norm."),
        (r"^encoder\.layers\.(\d+)\.fc1\.", r"encoder.layers.\1.feed_forward.intermediate_dense."),
        (r"^encoder\.layers\.(\d+)\.fc2\.", r"encoder.layers.\1.feed_forward.output_dense."),
    ]
    for pat, rep in rules:
        if re.search(pat, k):
            return re.sub(pat, rep, k)
    return k  # encoder.layer_norm, encoder.layers.N.final_layer_norm 은 이름이 같다


def build(device="cpu", path=None):
    """(model, head) — model: Wav2Vec2Model, head: Linear(1024, 2). 입력은 det.prepare 와 같은 layer_norm 파형."""
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import Wav2Vec2Config, Wav2Vec2Model

    cfg_path = hf_hub_download(REPO, "config.json", local_dir=LOCAL)
    w_path = path or hf_hub_download(REPO, "model.safetensors", local_dir=LOCAL)
    with open(cfg_path) as f:
        cfg = Wav2Vec2Config(**{k: v for k, v in json.load(f).items() if not k.startswith("_")})
    cfg.apply_spec_augment = False
    cfg.layerdrop = 0.0
    model = Wav2Vec2Model(cfg)
    head = torch.nn.Linear(cfg.hidden_size, 2)
    sd = load_file(w_path)
    mapped, head_sd = {}, {}
    for k, v in sd.items():
        if k.startswith("proj_fc."):
            head_sd[k.split(".", 1)[1]] = v
            continue
        if k.startswith("head."):  # 추가 학습 결과로 저장한 파일
            head_sd[k.split(".", 1)[1]] = v
            continue
        nk = _map_key(k[len("w2v."):] if k.startswith("w2v.") else k)
        if nk is not None:
            mapped[nk] = v
    # 최신 torch 는 weight_norm 을 parametrizations 로 저장
    target = model.state_dict()
    if "encoder.pos_conv_embed.conv.parametrizations.weight.original0" in target:
        for a, b in (("weight_g", "original0"), ("weight_v", "original1")):
            if f"encoder.pos_conv_embed.conv.{a}" in mapped:
                mapped[f"encoder.pos_conv_embed.conv.parametrizations.weight.{b}"] = mapped.pop(
                    f"encoder.pos_conv_embed.conv.{a}")
    missing, unexpected = model.load_state_dict(mapped, strict=False)
    missing = [m for m in missing if "adapter" not in m]
    if missing or unexpected:
        raise RuntimeError(f"가중치 이름 불일치: missing={missing[:5]} unexpected={unexpected[:5]}")
    head.load_state_dict(head_sd)
    return model.to(device), head.to(device)


def logits(model, head, wav):
    """wav: (B, L) float 텐서 → (B, 2) 로짓. 시간 평균 풀링."""
    return head(model(wav).last_hidden_state.mean(dim=1))


def save(model, head, path):
    from safetensors.torch import save_file
    sd = {f"w2v.{k}": v.contiguous() for k, v in model.state_dict().items()}
    sd.update({f"head.{k}": v.contiguous() for k, v in head.state_dict().items()})
    save_file({k: v.cpu() for k, v in sd.items()}, path)


def check(n=8):
    """같은 4초 창에서 ONNX 와 로짓 차이를 잰다."""
    import numpy as np
    import torch
    from server.attribution import local_windows
    from server.detector import get_detector
    from tools.bench_ko import _load16, read_manifest

    rows = [r for r in read_manifest("data/bench_ko/manifest.csv")
            if r["channel"] == "clean" and r["source"] in ("zeroth", "mlaad")][::97][:n]
    det = get_detector()
    model, head = build("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    dev = next(model.parameters()).device
    for r in rows:
        crops, _ = local_windows(det.prepare(_load16(os.path.join("data/bench_ko", r["path"]))), det)
        x = np.stack([np.pad(c, (0, max(0, det.fixed_len - len(c))))[: det.fixed_len] for c in crops[:2]])
        with torch.no_grad():
            lt = torch.log_softmax(logits(model, head, torch.from_numpy(x).float().to(dev)), -1)[:, 1].cpu().numpy()
        po = np.asarray(det.predict(list(x)))
        pt = 1 - np.exp(lt)
        print(f"{r['id'][:40]:<40} onnx P(fake) {np.round(po, 4)}  torch {np.round(pt, 4)}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.check:
        check()
