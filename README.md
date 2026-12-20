# Voice Deepfake Profiler

딥페이크 음성의 판단 근거를 시간×주파수 영역에 하이라이트하는 웹 프로파일러.

```
음성 ─┬─▶ ① 탐지  MMS-300M-AntiDeepfake (4.0 s 창) ─▶ P(fake) 창 평균·최대, 구간 곡선
      ├─▶ ② 근거  시간×주파수 occlusion (①을 수백 번) ─▶ Δp 히트맵 → 의심 영역 R1..Rk
      ├─▶ ③ 교차검증 신호처리 음향 단서               ─▶ F0 미세변동·억양·디지털 무음·고역 절벽·대역폭
      ├─▶ ④ 텍스트 whisper-large-v3-turbo            ─▶ 의심 영역에 단어 연결
      └─▶ ⑤ 설명  GPT(키 있으면) / 규칙 기반 템플릿  ─▶ 숫자 grounding 검증
```

## 모델 선택 이유

| 단계 | 필요한 작업 | 모델 | 이유 |
|---|---|---|---|
| ① 탐지 | 처음 보는 생성기·실환경·학습 외 실제 음성에서도 안정적인 점수 (occlusion이 이 점수의 변화를 쓰므로) | `SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake-NDA` | MMS-300M(1,000+개 언어 사전학습)을 다국어 실제·가짜 대규모 데이터로 사후학습(Post-training for Deepfake Speech Detection, arXiv 2506.21090). Arena In-the-Wild EER 3.77% (XLSR-SLS 7.46%), 2026-11 기준 63개 중 12위, 6 GB GPU에 올라가는 크기 중 상위. **실측 (In-the-Wild 3,702개, 파형 정규화 + 0 패딩)**: EER 2.32% (XLSR-SLS 같은 조건 3.62%, 팀 WavLM 8.76%). 실제 노래(일본어) 앞 20 s는 평균 P(fake) 0.22로 진짜 쪽, Windows TTS 2개는 0.9996으로 가짜. **라이선스 CC BY-NC-SA 4.0(비상업)**. 이전 기본 XLSR-SLS는 `ONNX_MODELS=xlsr-sls`로 사용 가능 |
| ④ 텍스트 | 의심 구간 ↔ 단어 시간 정렬 | `openai/whisper-large-v3-turbo` | `return_timestamps="word"` 지원, large-v3에서 디코더만 4층으로 줄여 빠름 |
| ⑤ 설명 | 판단이 아니라 JSON 숫자를 한국어로 정확히 옮기기 | OpenAI GPT (`OPENAI_API_KEY`가 있으면 기본, `OPENAI_MODEL`) → 실패 시 규칙 기반 템플릿 | GPT는 계산된 해석(findings)을 자연스러운 문장으로 옮기고, 숫자는 grounding으로 검증. 템플릿은 숫자·판정 방향이 항상 맞고 즉시 생성. `EXPLAINER=local`이면 `LGAI-EXAONE/EXAONE-4.0-1.2B` — 실측에서 소제목 비우기, 기준 방향 반대 서술("0.403%가 <0.35% 기준 초과"), CPU 168 s가 나와 기본에서 뺌. 빈 소제목은 템플릿으로 자동 대체되지만 논리 오류는 grounding이 못 잡음 |

오디오-LLM(Qwen2-Audio, Qwen3-Omni 등)은 넣지 않았습니다. 학습 없이 쓰면 딥페이크 설명에서 환각이 심하고(TriDF 벤치마크),
음향 아티팩트보다 말 내용에 끌리는 경향이 보고되어 판단 근거로 쓰기 어렵습니다.

## 설치·실행

Python 3.12 이상 (3.14에서 확인). fairseq는 쓰지 않습니다.

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
bash setup.sh                 # CUDA torch → requirements(onnxruntime-gpu 포함) → 모델 미리 받기
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

`setup.sh`가 받는 것:
- `models/MMS-300M-AntiDeepfake-NDA/mms-300m-antideepfake-nda.onnx` (1.26 GB) — 커밋 `b6796049` 고정
  (`ONNX_MODELS=xlsr-sls`면 `models/XLSR-SLS/xlsr-sls.onnx` 1.36 GB, 커밋 `6b99ebc9`)
- Whisper, EXAONE (HF 캐시, EXAONE은 `EXPLAINER=local`일 때만 사용 — `--skip-llm`으로 생략 가능)

탐지 모델은 저장소가 공식 체크포인트(`MMpaper_model.pth`)를 ONNX로 내보낸 그래프를 onnxruntime으로 실행합니다.
저장소의 Python 코드를 import 하지 않으므로 fairseq 등이 필요 없습니다.
(XLSR-SLS 저장소 README가 언급하는 `_net.py`·`xlsr_sls.py`는 실제로 올라와 있지 않습니다.)
입력 길이는 ONNX 입력 shape에서 읽고(AntiDeepfake 64,000 · XLSR-SLS 64,600), 출력은 로짓이든 log-softmax든 log-softmax로 맞춘 뒤 index 1(bona fide)을 씁니다.
AntiDeepfake의 index 1 = real은 TTS(index 0 우세)와 실제 노래(index 1 우세)로 확인했습니다.

**첫 실행 때 꼭 확인할 것**
1. `GET /api/health` 의 `provider`가 `CUDAExecutionProvider`인지 (CPU면 occlusion이 매우 느림).
2. 명백한 실제 녹음 하나, TTS 하나를 넣어 P(fake) 방향이 맞는지. 출력은 bona fide log-softmax(index 1)라
   `P(fake) = 1 − exp(score)` 로 변환합니다 (확률·로짓으로 오면 자동 감지 + 경고 로그).

## 고정 입력 길이 처리

탐지기는 **정확히 L 샘플(AntiDeepfake 64,000 ≈ 4.0 s, XLSR-SLS 64,600 ≈ 4.04 s)** 만 받습니다 (짧으면 뒤에 0, 길면 창으로 나눔).
그 전에 **파일 전체 파형을 평균 0·분산 1로 정규화**합니다(`detector.prepare`). 탐지 창과 occlusion은 정규화된 파형 위에서, 스펙트로그램·음향 단서·ASR은 원본에서 계산합니다.
앙상블이면 가장 긴 L로 창·컨텍스트를 만들고, 짧은 모델은 그 앞부분만 봅니다.
- 전체 점수: L 샘플 창을 0.5 s 간격으로 밀며 점수를 내고 **평균**(화면·설명에 **최대 창**도 함께 표시 — 부분 합성은 평균이 희석됨)
- occlusion: 각 셀을 중심으로 정확히 L 샘플 컨텍스트를 잘라 넣음
- L보다 짧은 음성: 뒤를 0으로 채우고 원래 구간만 가림. `DETECTOR_PAD=tile`(반복)이면 **모든 반복본의 같은 시점을 함께 가림** (한 곳만 가리면 Δp 희석)

**왜 정규화·0 패딩인가** — In-the-Wild 3,702개(진짜 2,317 · 가짜 1,385) 실측, `python -m tools.eval_detector`:

| AntiDeepfake 입력 처리 | EER | 2 s 미만 | 4 s 이상 |
|---|---|---|---|
| 정규화 없음 + 반복 (이전 기본) | 10.71% | 22% | 4.6% |
| 정규화 없음 + 0 패딩 | 7.80% | | 4.6% |
| 정규화 + 반복 | 4.13% | 11.59% | 0.69% |
| **정규화 + 0 패딩 (기본)** | **2.32%** | 7.11% | 0.69% |
| 원본 PyTorch, 파일 전체 길이 (참고) | 2.40% | | |

AntiDeepfake 원본 추론 코드는 `layer_norm(wav, wav.shape)`로 파형을 정규화하는데, Arena ONNX 그래프에는 이 단계가 없습니다
(같은 4 s 입력을 정규화해서 넣으면 ONNX와 원본 PyTorch 로짓 차이 ≤ 1e-4, 정규화하지 않으면 최대 1.17).
XLSR-SLS도 정규화로 10.02% → 3.62%라 같은 기본값을 씁니다(원본 코드로는 확인 못 함).

## 설정 (환경변수)

| 변수 | 기본값 | 설명 |
|---|---|---|
| `DETECTOR_BACKEND` | `onnx` | `onnx`(Arena ONNX 탐지기) · `hf`(transformers 분류 모델, 예: 팀 WavLM) · `mock`(UI 개발) |
| `ONNX_MODELS` | `antideepfake` | 프리셋 `antideepfake` · `xlsr-sls` 또는 `repo:파일.onnx[@rev]`, 콤마로 앙상블(예: `antideepfake,xlsr-sls`, VRAM 약 2배). 입력 (B, L)·출력 (B, 2), index 1 = bona fide 형식이어야 함 |
| `DEVICE` | `auto` | `cuda`/`cpu` 강제 |
| `BATCH_SIZE` | `8` | 탐지기 배치. 6 GB GPU에서 8 ≈ VRAM 2.6 GB |
| `ASR_DEVICE` · `EXPLAINER_DEVICE` | `DEVICE` | 모델별 장치. VRAM이 작으면 `EXPLAINER_DEVICE=cpu` |
| `DETECTOR_MODELS` | – | `hf` 백엔드용 체크포인트 |
| `ASR_MODEL` | `openai/whisper-large-v3-turbo` | `ASR=off`로 끔 |
| `ASR_LANGUAGE` | `auto` | Whisper 언어 자동 감지. `korean` 등으로 고정 가능 — 다른 언어 음성을 korean으로 강제하면 단어 시각이 한 덩어리로 뭉침(일본어 노래 실측) |
| `DETECTOR_INPUT_NORM` | `auto` | `auto`(저장소별 기본 `config.ONNX_INPUT_NORM`: AntiDeepfake·XLSR-SLS = `layer_norm`) · `layer_norm` · `none`. 앙상블에서 모델마다 다르면 입력별로 정규화 |
| `DETECTOR_PAD` | `zero` | 고정 길이보다 짧은 입력 채우기. `zero`(뒤에 0) · `tile`(반복) |
| `REGION_MIN_PFAKE` | `0.5` | 최대 창 P(fake)가 이보다 낮으면 의심 영역을 표시하지 않음(히트맵은 유지). 실제 음성에서 "덜 실제 같은 곳"이 근거처럼 보이는 것을 막음 |
| `REGION_PEAK_MIN_DELTA` | `1.5` | 위 규칙의 예외. 시간 칸 하나를 가렸을 때 Δlogit이 이 값 이상이면 그 구간만 '부분 합성 가능성(약한 근거)'으로 표시. `inf`면 끔 |
| `PARTIAL_MIN_PFAKE` | `0.5` | '일부 구간 합성 의심' 판정: 최대 창 P(fake) 하한 |
| `PARTIAL_MIN_CONTRAST` | `5.0` | 같은 판정: 최대 창 logit이 창 logit 중앙값보다 이만큼 높아야 함(코덱 잡음처럼 고르게 오른 경우를 거름). `inf`면 끔 |
| `EXPLAINER` | 키 있으면 `openai`, 없으면 `template` | `openai`(GPT, `OPENAI_API_KEY`·`OPENAI_MODEL`, 실패 시 template) · `template`(규칙 기반) · `local`(EXAONE) · `api`(HF Inference, `EXPLAINER_API_MODEL`) · `auto`(local → 실패 시 template) |
| `TIME_CELL` | `0.5` | occlusion 셀 길이. 1.0이면 forward 수 절반 |
| `OCCLUSION_SCORE` | `logit` | 기여도 단위. `logit`(Δ log-odds, 포화에 강함) · `prob`(Δp) |
| `OCCLUSION_MODE` | `both` | `noise`(같은 에너지 랜덤 위상 잡음) · `zero`(무음) · `both`(둘 다 가려 부호가 같은 기여만 인정, forward 2배) |
| `MAX_SECONDS` | `20` | 분석 길이 상한 |

20초 음성 ≈ 40셀 × (1 + 9×2방식) = 약 760회 탐지기 forward (각 약 4 s). GPU 권장. `TIME_CELL=1.0`이면 절반, `OCCLUSION_MODE=noise`면 약 400회.

**왜 두 방식인가**: TTS 샘플 2개에서 잡음 마스크와 무음 마스크의 기여도 상관이 0.38–0.47에 그쳤고, 잡음 마스크로 양(+)인 셀 중 무음 마스크로도 양인 것은 약 1/3. 랜덤 시드를 바꾼 반복은 상관 0.98로 거의 같았으므로, 흔들림의 원인은 시드가 아니라 마스킹 방식 자체. 그래서 두 방식이 같은 방향을 가리킨 셀만 근거로 남긴다(크기는 작은 쪽). 화면의 "마스킹 일치율"이 이 비율.

## 해석

- 기여도 단위는 기본 **Δlogit**(log-odds 차이). 탐지기가 P(fake)≈0.99999로 포화되면 Δp는 1e-6 수준이라 히트맵이 비지만 log-odds 차이는 남음. `OCCLUSION_SCORE=prob`이면 Δp
- **빨강 셀**: 가리면 fake 점수가 내려감 → 모델의 '가짜' 근거
- **파랑 셀**: 가리면 fake 점수가 올라감 → '실제' 쪽 근거이거나 마스킹이 부자연스러웠음
- **8 kHz 위**: 모델 입력이 16 kHz라 기여도 없음. 원본 샘플레이트 기준 유효대역폭(흰 점선)·고역 절벽 단서가 담당
- 음향 단서는 모델과 독립적인 교차검증. 모델과 단서가 엇갈리면 설명에서 그렇게 말함

## 휴리스틱 임계값 보정 (권장)

```bash
python -m tools.calibrate /data/ASVspoof2019_LA/bonafide --limit 500   # → server/reference_stats.json
```
실제 음성 분포의 백분위로 판정하게 바뀝니다(학습 아님). 한국어 실제 음성으로 만들면 더 맞습니다.

## 테스트 (torch·onnxruntime 없이)

```bash
python tests/test_pipeline.py   # mock 탐지기로 전체 파이프라인
python tests/test_arena.py      # 점수 변환(로짓·log-softmax), 고정 길이, 0 패딩·반복 마스킹, 정규화 경로, ONNX 탐지기(가짜 세션)
python -m tools.eval_detector --audio-dir <폴더> --meta <file,label CSV>   # 실제 모델 EER (라벨 있는 데이터)
python -m tools.build_demo      # 서버 없이 여는 demo.html
```

## 한계

- AntiDeepfake는 다국어 학습이지만 한국어·통화 코덱 음성 성능은 직접 검증 필요. 실제 대화 음성 검증은 In-the-Wild(영어) 3,702개뿐
- AntiDeepfake 라이선스는 CC BY-NC-SA 4.0 — 비상업 용도로만 사용 가능
- occlusion은 모델이 포화(P≈1)되면 Δp가 사라짐 → 기본을 Δlogit으로 둠. 잡음/무음 마스크 합의(`both`)로 마스킹 아티팩트를 줄였지만, 두 방식 모두에 공통인 편향은 남을 수 있음 → 상대 크기로 해석
- ONNX는 Arena가 공식 체크포인트에서 내보낸 것. AntiDeepfake는 원본 PyTorch 가중치와 직접 비교해 정규화한 입력에서 로짓이 일치함을 확인(차이 ≤ 1e-4)
- In-the-Wild는 영어 유명인 음성 — 한국어 통화 음성에서의 EER은 별도 측정 필요
- RTX 20xx(Turing)는 bf16 미지원 → `EXPLAINER=local`일 때 EXAONE을 fp16으로 로드
