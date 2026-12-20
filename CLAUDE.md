# CLAUDE.md

이 저장소에서 작업하는 Claude Code를 위한 안내. 사람용 설명은 README.md 참고.

## 프로젝트 개요

딥페이크 음성의 **판단 근거**를 시간×주파수 영역에 하이라이트하는 웹 프로파일러.
캡스톤디자인(딥페이크·음성변조 검출 + 판단 이유 설명) 프로젝트의 일부.
지금은 공개 체크포인트 추론, black-box occlusion, 신호처리 통계로 구성돼 있다. 학습할 GPU·데이터 여건이 부족해서 그렇게 한 것이지 원칙은 아니다.

파이프라인 (`server/pipeline.py: analyze_array`):
1. 탐지: 파일 전체 파형 정규화(`detector.prepare`) → MMS-300M-AntiDeepfake(ONNX)로 4.0 s 창별 P(fake) → 창 평균(전체 점수) + 최대 창
   + `pipeline.partial_check`: 최대 창이 나머지보다 두드러지게 fake 쪽이면 '일부 구간 합성 의심'(전체 판정과 별개)
2. 근거: 시간(0.5 s) × 주파수 대역(8개, 0–8 kHz) 셀 occlusion (잡음·무음 두 방식 합의) → Δlogit 히트맵 → 의심 영역 R1..Rk
3. 교차검증: 모델과 독립적인 음향 단서 (F0 미세변동, 억양 범위, 디지털 무음, 고역 절벽, 구간별 대역폭)
4. 텍스트: Whisper 단어 타임스탬프 → 의심 영역에 단어 연결
5. 설명: evidence JSON(+ `explainer.interpret`가 계산한 해석 `findings`: 근거가 몰린 대역 묶음·말소리/쉼 비율·구간별 해석·음향 단서와의 일치 여부) → 규칙 기반 템플릿(기본) 또는 LLM이 한국어 문장으로 "번역" → 숫자 grounding 검증.
   소제목은 결론 / 모델이 본 곳 / 교차 확인 / 한계. 숫자 나열보다 "그래서 무슨 뜻인지"를 쓰고, XAI 결과가 결론의 이유로 이어지게 한다.

## 모델 (교체 시 README의 "모델 선택 이유" 표도 함께 갱신)

| 역할 | 모델 | 위치 |
|---|---|---|
| 탐지 | `SpeechAntiSpoofingBenchmarks/MMS-300M-AntiDeepfake-NDA` (onnxruntime, 입력 64,000 샘플, 로짓 출력, 파일 전체 layer_norm, 커밋 `b6796049` 고정, **CC BY-NC-SA 4.0 비상업**, In-the-Wild 3,702개 EER 2.32%). 예비: XLSR-SLS (`ONNX_MODELS=xlsr-sls`, 64,600, 같은 조건 EER 3.62%) | `server/detector.py: OnnxDetector`, 프리셋은 `config.ONNX_PRESETS` |
| 전사 | `openai/whisper-large-v3-turbo` | `server/transcribe.py` |
| 설명 | OpenAI GPT (`OPENAI_API_KEY`가 있으면 기본 `EXPLAINER=openai`, 모델 `OPENAI_MODEL` 기본 `gpt-4o-mini`, 표준 라이브러리 HTTP라 추가 패키지 없음, 실패 시 템플릿). 키가 없으면 규칙 기반 템플릿. 선택: `LGAI-EXAONE/EXAONE-4.0-1.2B` (`EXPLAINER=local`, 논리 오류 있음) | `server/explainer.py: _openai` / `template_explanation` / `_local_llm` |

설정은 전부 `server/config.py`의 환경변수. 새 설정값도 여기에 추가한다.

## 명령어

```bash
# 테스트 — torch·onnxruntime·네트워크 없이 돈다. 변경 후 반드시 모두 실행
python tests/test_pipeline.py
python tests/test_arena.py
python tests/test_bench.py

# UI 확인용 단일 HTML (mock 탐지기 + 합성 신호)
python -m tools.build_demo demo.html

# 실제 실행 (Python 3.12+, 이 PC는 .venv = Python 3.14 + CUDA torch + onnxruntime-gpu)
bash setup.sh
uvicorn server.app:app --host 0.0.0.0 --port 8000

# 탐지기 EER (라벨 있는 데이터, 서버와 같은 전처리)
python -m tools.eval_detector --audio-dir data/release_in_the_wild --meta data/release_in_the_wild/meta.csv --manifest incoming/eval/eval_1gb/selected_manifest.csv

# 한국어 벤치마크 (data/bench_ko/manifest.csv: 음성 진위 real/fake/partial × 내용 phishing/normal × 채널)
python -m tools.bench_make zeroth --parquet <zeroth parquet...>   # 진짜. 그 밖에 mlaad / sapi / import / partial / channel
python -m tools.bench_ko eval --manifest data/bench_ko/manifest.csv --out data/bench_ko/results/scores.csv
python -m tools.bench_ko xai  --manifest data/bench_ko/manifest.csv --out data/bench_ko/results/xai.csv --limit 100
python -m tools.bench_ko report --scores data/bench_ko/results/scores.csv --xai data/bench_ko/results/xai.csv

# 음향 단서 기준 분포 (학습 아님)
python -m tools.calibrate <bonafide_폴더> --limit 500
```

개발 중 모델 없이 돌릴 때: `DETECTOR_BACKEND=mock ASR=off EXPLAINER=template`

GPT 설명을 쓸 때는 evidence JSON(받아쓰기 문장 포함)이 OpenAI로 전송된다. 외부로 보내면 안 되는 음성은 `EXPLAINER=template`.

## 구조

```
server/
  config.py       환경변수 설정, 대역 경계·의미, 휴리스틱 임계값
  pipeline.py     전체 흐름, 결과 JSON 조립
  detector.py     OnnxDetector(AntiDeepfake·XLSR-SLS) / HFDetector(transformers) / MockDetector, pad_fixed, 점수 변환
  attribution.py  occlusion_map, local_windows, top_regions, band_summary
  forensics.py    YIN F0, 에너지, 대역폭 트랙, 스펙트럼 절벽, 단서 판정
  spectral.py     STFT/iSTFT, 멜 축 표시용 스펙트로그램(uint8 base64)
  transcribe.py   Whisper
  explainer.py    evidence 구성, 프롬프트, LLM/템플릿, grounding_check
  app.py          FastAPI (/, /api/health, /api/analyze, /api/analyze_stream: NDJSON 진행 단계 → 결과)
web/              바닐라 JS + canvas (빌드 없음). index.html / app.js / style.css
tools/            setup·데모·보정·모델 다운로드·탐지기 평가(eval_detector) 스크립트
                  bench_make(한국어 벤치마크 데이터·부분 합성·전화 코덱) / bench_ko(목록 형식·평가·XAI 위치 정확도)
tests/            mock 기반 테스트
models/           (gitignore 대상) models/<저장소 이름>/<파일>.onnx 다운로드 위치
```

## 반드시 지킬 것

- **고정 입력 길이.** 탐지기에 들어가는 모든 입력은 `detector.fixed_len` 샘플이어야 한다(ONNX 입력 shape에서 읽음: AntiDeepfake 64,000 · XLSR-SLS 64,600, 앙상블이면 최대값).
  - 새 분석을 추가할 때 `detector.fixed_len`을 확인하고 `attribution._crop_for_cell` / `local_windows` 규칙을 따를 것.
  - 음성이 fixed_len보다 짧으면 `DETECTOR_PAD`(기본 `zero`: 뒤에 0)로 채운다. `tile`이면 모델이 반복 입력을 보므로 마스크를 **모든 반복본**에 적용해야 Δp가 희석되지 않음.
- **입력 정규화.** 탐지기에 넣는 파형은 반드시 `det.prepare(y16)` 결과(AntiDeepfake·XLSR-SLS: 파일 전체 layer_norm). 창 자르기·occlusion은 이 파형 위에서 하고, 스펙트로그램·음향 단서·ASR은 원본 `y16`을 쓴다.
  Arena ONNX에는 원본 코드의 `layer_norm`이 빠져 있어 정규화 없이 넣으면 In-the-Wild EER이 2.32% → 7.80%로 나빠진다(`tools/eval_detector.py` 실측). 새 ONNX 모델은 `config.ONNX_INPUT_NORM`에 정규화 여부를 적고 라벨 데이터로 EER을 재서 정할 것.
- **점수 방향.** ONNX 출력 (B, 2)의 index 1 = bona fide. `log_softmax2`로 정규화(AntiDeepfake는 로짓, XLSR-SLS는 log-softmax) 후 `bonafide_score_to_pfake`로만 변환. 다른 곳에서 직접 뒤집지 말 것.
- **같은 길이끼리 배치.** HFDetector는 패딩이 결과를 바꾸므로 길이별로 묶어 배치한다. 이 규칙을 깨지 말 것.
- **LLM은 판단하지 않는다.** 설명 LLM은 evidence JSON의 숫자만 문장으로 옮긴다. 프롬프트를 바꿔도
  `grounding_check` 가 통과하는지 확인하고, 새 수치를 evidence에 넣을 때는 `build_evidence`에 추가할 것
  (그래야 grounding이 그 숫자를 허용함).
- **오디오-LLM을 판단 근거로 넣지 말 것.** 학습 없이 쓰면 환각이 심하다는 근거가 있음(README 참고). 넣더라도 "검증 안 된 보조 의견"으로 분리 표시.
- **기여도(Δ) 해석.** 기본 단위는 Δlogit(log-odds, `OCCLUSION_SCORE=logit`), `prob`이면 Δp. 탐지기는 TTS에서 P(fake)≈0.99999로 포화돼 Δp가 1e-6 수준으로 사라지므로 logit이 기본.
  양수 = 가리면 fake 쪽 점수가 내려감 = fake 근거. 음수 = real 근거 또는 마스킹 아티팩트. UI 색(빨강/파랑)과 설명 문구가 이 정의와 일치해야 함.
  최대 창 P(fake) < `REGION_MIN_PFAKE`(0.5)면 `regions`를 비우고 `occlusion.regions_suppressed=true` — 실제 쪽 판정에서 양(+) 셀은 근거가 아님.
  예외: 시간 칸 하나의 Δlogit이 `REGION_PEAK_MIN_DELTA`(1.5) 이상이면 그 칸과 겹치는 영역만 남기고 `regions_local_peak=true`, `peak_time`, `peak_delta`(부분 합성 가능성, 약한 근거). 기준값은 한국어 벤치마크로 정함(놓친 부분 합성 22% 회복, 진짜 오표시 1.9%).
  `regions[].delta_p_max`·`matrix`는 이름과 달리 `occlusion.score` 단위를 따른다(계약 호환 때문에 이름 유지). 화면 라벨은 `occlusion.score_label`.
- **부분 합성 판정.** 창 평균은 1–2초 합성 구간을 묻어 버린다(한국어 벤치마크 부분 합성 놓침 82.5%). `partial_check`는
  최대 창 P(fake) ≥ `PARTIAL_MIN_PFAKE`(0.5) 이고 최대 창 logit − 창 logit 중앙값 ≥ `PARTIAL_MIN_CONTRAST`(5.0)일 때 `overall.partial.suspected`.
  최대 창만 쓰면 Opus 코덱 진짜 음성 오판이 27–39%라 '튀는 정도'로 거른다. 코덱은 대역 특징으로 구별되지 않아 채널별 기준은 두지 않음.
  기준값은 화자 절반으로 정하고 절반으로 검증(`data/bench_ko/results/partial/`의 collect.py·grid.py). 1초 미만 합성은 여전히 절반가량 놓친다.
- **8 kHz 이상**은 모델 입력 범위 밖(16 kHz). 이 영역에 기여도를 그리지 말고, 원본 SR 기반 음향 단서(대역폭·절벽)만 다룬다.
- **음향 단서 임계값은 휴리스틱**이다. 새 단서를 추가하면 `config.HEURISTICS`에 기준을 두고, 가능하면 `reference_stats.json` 백분위 판정도 지원.
- 탐지 모델은 ONNX 그래프만 읽는다(저장소 Python 코드 import 금지). 새 모델은 `ONNX_MODELS`에 `repo:파일.onnx@커밋`으로 고정해 추가하고, 입력 (B, L)·출력 (B, 2) 형식과 index 1 = bona fide인지 TTS·실제 음성으로 확인. 자주 쓰면 `config.ONNX_PRESETS`에 이름을 붙인다.

## 결과 JSON 계약 (web/app.js가 의존)

`overall{p_fake, p_fake_max_window, n_windows, aggregation, per_model, partial{suspected, window, p_fake, median_p_fake, contrast, min_contrast, min_p_fake}, verdict, detectors}`,
`spectrogram{sr, fmax, duration, n_rows, n_cols, row_hz, data_b64}` (row 0 = 저역, 멜 간격),
`local_curve[{start,end,center,p_fake}]`, `occlusion{bands, band_meaning, time_edges, matrix[band][time], time_importance, context_sec, tiled_short_input, padded_short_input, pad_mode, input_norm, mode, mask_agreement, score, score_label, regions_suppressed, regions_min_p_fake, regions_local_peak, regions_peak_min_delta, peak_time, peak_delta, n_forward, speech_ratio}`,
`regions[{id,t_start,t_end,f_lo,f_hi,band_meaning,delta_p_max,words,local}]`, `band_summary`, `cues[{id,name,value,unit,flag,reference,detail,extra,ref_percentile}]`,
`tracks{f0{t,hz}, bandwidth[{t,bw_hz}], digital_silence[[a,b]]}`, `transcript{text,words[{text,start,end}]}`,
`explanation{text, backend, model, grounding{ok, ungrounded_numbers}, evidence{..., findings{region_readings, cross_checks, ...}}, errors}` (LLM 출력에 빈 소제목이 있으면 template로 대체, 사유는 errors), `meta`.

필드를 바꾸면 `web/app.js`와 `tools/build_demo.py` 출력도 확인하고, 데모를 다시 빌드해 화면이 깨지지 않는지 볼 것.

## 스타일

- 사용자 노출 문자열·주석은 한국어. 코드 식별자는 영어.
- 백엔드는 numpy/scipy 우선, 무거운 의존성(torch·transformers·onnxruntime)은 함수 안에서 지연 import
  → mock 테스트가 의존성 없이 돌아야 함.
- 프론트엔드는 프레임워크·빌드 도구 없이 유지.

## 알려진 제약

- Arena 저장소의 원본 래퍼 코드(`_net.py` 등)는 올라와 있지 않음 → 전처리는 원본 모델 코드(AntiDeepfake: `layer_norm`)와 In-the-Wild 실측으로 정함. 모델 카드의 "짧으면 반복"보다 0 패딩이 EER이 낮음(4.13% → 2.32%).
- 실제 음성 검증: In-the-Wild 3,702개(영어 유명인, `data/`, gitignore)에서 EER 2.32%. 한국어 대화·통화 음성 오탐률은 아직 모름.
- GPU는 RTX 2060 6GB(Turing, bf16 미지원) → EXAONE은 fp16. 탐지기(배치 8, ≈2.6 GB)+Whisper(fp16)를 GPU에 둔다. `EXPLAINER=local`로 EXAONE까지 GPU에 올리면 VRAM이 넘쳐 분석 1회가 10분 이상 → `EXPLAINER_DEVICE=cpu`.
- 공개 탐지 모델은 영어(ASVspoof 계열) 학습 — 한국어·통화 코덱 음성 성능은 별도 검증 필요.
- occlusion 비용: 20 s 음성 ≈ 760회 forward (`OCCLUSION_MODE=both`). `TIME_CELL=1.0`이면 절반, `noise` 단독이면 약 400회.
- 마스킹 방식 의존성: 잡음/무음 마스크 기여도 상관 0.38–0.47(TTS 2개 실측), 시드 반복은 0.98 → 시드 평균은 효과 없음. `attribution.consensus`가 부호 일치 셀만 남김.
