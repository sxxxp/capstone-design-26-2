"""추가 학습용 데이터 다운로드 (일회성)."""
import os, random
import huggingface_hub as h
api = h.HfApi()
HARD = {"Fish-S2-Pro", "VoxCPM2", "Qwen3-TTS-12Hz-0.6B-Base", "Qwen3-TTS-12Hz-1.7B-Base", "MOSS-TTS-1.7B", "MOSS-TTS-8B"}
files = {}
for f in api.list_repo_tree("mueller91/MLAAD", repo_type="dataset", path_in_repo="fake/ko", recursive=True):
    if getattr(f, "size", 0) and f.path.endswith(".wav"):
        files.setdefault(f.path.split("/")[2], []).append(f.path)
rng = random.Random(1)
todo = []
for g, fs in sorted(files.items()):
    fs = sorted(fs)
    rng.shuffle(fs)
    todo += fs[: (600 if g in HARD else 250)]
print("mlaad files", len(todo), flush=True)
from concurrent.futures import ThreadPoolExecutor
def get(p):
    if not os.path.exists(os.path.join("data/_dl/mlaad", p)):
        h.hf_hub_download("mueller91/MLAAD", p, repo_type="dataset", local_dir="data/_dl/mlaad")
with ThreadPoolExecutor(16) as ex:
    for i, _ in enumerate(ex.map(get, todo)):
        if i % 500 == 0:
            print(i, flush=True)
for s in (1, 2):
    h.hf_hub_download("kresnik/zeroth_korean", f"data/train-0000{s}-of-00006.parquet", repo_type="dataset", local_dir="data/_dl/zeroth")
print("done", flush=True)
