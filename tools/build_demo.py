"""서버 없이 열리는 단일 HTML 데모 생성 (mock 탐지기 + 합성 음성 + 가상 전사).
  python -m tools.build_demo  →  demo.html
"""
import base64
import json
import os
import sys
import tempfile

os.environ.setdefault("DETECTOR_BACKEND", "mock")
os.environ.setdefault("ASR", "off")
os.environ.setdefault("EXPLAINER", "template")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from server.audio_io import load_audio  # noqa: E402
from server.pipeline import analyze_array  # noqa: E402
from tools.make_demo_audio import make  # noqa: E402

DEMO_WORDS = {  # 데모용 가상 전사 (합성 신호에는 실제 말소리가 없음)
    "text": "여보세요 엄마 나야 지금 급하게 돈 좀 보내줘",
    "model": "demo (가상 전사)",
    "words": [
        {"text": "여보세요", "start": 0.15, "end": 0.9}, {"text": "엄마", "start": 1.1, "end": 1.6},
        {"text": "나야", "start": 1.85, "end": 2.6}, {"text": "지금", "start": 3.55, "end": 4.0},
        {"text": "급하게", "start": 4.15, "end": 4.75}, {"text": "돈", "start": 4.95, "end": 5.3},
        {"text": "좀", "start": 5.4, "end": 5.65}, {"text": "보내줘", "start": 5.8, "end": 6.45},
    ],
}


def main(out="demo.html"):
    wav = make(os.path.join(tempfile.mkdtemp(), "demo_partial_fake.wav"))
    data = open(wav, "rb").read()
    y, sr = load_audio(data)
    result = analyze_array(y, sr, "demo_partial_fake.wav (합성 신호)", transcript_override=DEMO_WORDS)
    web = os.path.join(ROOT, "web")
    html = open(os.path.join(web, "index.html"), encoding="utf-8").read()
    css = open(os.path.join(web, "style.css"), encoding="utf-8").read()
    js = open(os.path.join(web, "app.js"), encoding="utf-8").read()
    demo = {"result": result, "audio": "data:audio/wav;base64," + base64.b64encode(data).decode()}
    html = html.replace('<link rel="stylesheet" href="/static/style.css">', f"<style>\n{css}\n</style>")
    html = html.replace('<script src="/static/app.js"></script>',
                        "<script>window.DEMO = " + json.dumps(demo, ensure_ascii=False) + ";</script>\n"
                        f"<script>\n{js}\n</script>")
    banner = ('<div style="margin:14px 28px 0;padding:10px 14px;border:1px solid #ffb547;border-radius:8px;'
              'color:#ffb547;font-size:13px">데모 모드 — 합성 신호(0–3.2s ‘실제’ 흉내, 3.5–6.5s ‘합성’ 흉내)와 '
              'mock 탐지기·가상 전사로 만든 화면입니다. 실제 분석은 서버를 띄워 HF 모델로 실행하세요.</div>')
    html = html.replace('<div id="status"', banner + '\n<div id="status"', 1)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("wrote", out, f"{os.path.getsize(out) / 1024:.0f} KB")


if __name__ == "__main__":
    main(*(sys.argv[1:2]))
