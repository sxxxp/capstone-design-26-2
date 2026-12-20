"""실행: uvicorn server.app:app --host 0.0.0.0 --port 8000  (프로젝트 루트에서)"""
import asyncio
import json
import logging
import os

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .pipeline import AnalysisError, analyze_bytes

logging.basicConfig(level=logging.INFO)
WEB = os.path.join(os.path.dirname(os.path.dirname(__file__)), "web")

app = FastAPI(title="Voice Deepfake Profiler")
app.mount("/static", StaticFiles(directory=WEB), name="static")
_lock = asyncio.Lock()  # GPU 하나에서 동시 분석 방지


@app.get("/")
def index():
    return FileResponse(os.path.join(WEB, "index.html"))


@app.get("/api/health")
def health():
    from .detector import get_detector
    try:
        info = get_detector().info()
    except Exception as e:
        info = f"load error: {e}"
    return {"detector_backend": config.DETECTOR_BACKEND, "detectors": info,
            "asr": config.ASR_MODEL if config.ASR_ENABLED else None,
            "explainer": config.EXPLAINER, "max_seconds": config.MAX_SECONDS}


@app.post("/api/analyze")
async def analyze(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(413, "파일이 너무 큽니다 (30MB 제한)")
    async with _lock:
        try:
            result = await asyncio.to_thread(analyze_bytes, data, file.filename or "")
        except AnalysisError as e:
            raise HTTPException(400, str(e))
    return JSONResponse(result)


@app.post("/api/analyze_stream")
async def analyze_stream(file: UploadFile = File(...)):
    """/api/analyze 와 같은 분석을 하되, 실제 진행 단계를 NDJSON 한 줄씩 보낸다.
    {"type":"progress","stage","label","frac"} … 마지막에 {"type":"result","result"} 또는 {"type":"error","detail"}"""
    data = await file.read()
    if len(data) > 30 * 1024 * 1024:
        raise HTTPException(413, "파일이 너무 큽니다 (30MB 제한)")
    name = file.filename or ""
    loop = asyncio.get_running_loop()
    q = asyncio.Queue()

    def push(msg):
        loop.call_soon_threadsafe(q.put_nowait, msg)

    def on_progress(stage, label, frac):
        push({"type": "progress", "stage": stage, "label": label,
              "frac": None if frac is None else round(float(frac), 3)})

    async def run():
        if _lock.locked():
            push({"type": "progress", "stage": "queue", "label": "앞선 분석이 끝나기를 기다리는 중", "frac": None})
        async with _lock:
            try:
                result = await asyncio.to_thread(analyze_bytes, data, name, on_progress)
                push({"type": "result", "result": result})
            except AnalysisError as e:
                push({"type": "error", "detail": str(e)})
            except Exception as e:  # 스트림 도중이라 HTTP 상태코드를 바꿀 수 없음 → 메시지로 전달
                logging.exception("분석 실패")
                push({"type": "error", "detail": f"서버 오류: {type(e).__name__}"})
        push(None)

    async def gen():
        task = asyncio.create_task(run())
        try:
            while (msg := await q.get()) is not None:
                yield json.dumps(msg, ensure_ascii=False) + "\n"
        finally:
            await task

    return StreamingResponse(gen(), media_type="application/x-ndjson")
