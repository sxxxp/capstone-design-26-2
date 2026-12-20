import io
import os
import tempfile
from math import gcd

import numpy as np
from scipy.signal import resample_poly


def _load_av(data: bytes):
    """PyAV(ffmpeg 내장)로 m4a·aac·mp4·ogg·webm 등 디코딩. 시스템 ffmpeg 불필요."""
    import av
    with av.open(io.BytesIO(data)) as c:
        stream = next(s for s in c.streams if s.type == "audio")
        sr = stream.codec_context.sample_rate
        chunks = []
        for frame in c.decode(stream):
            a = frame.to_ndarray().astype(np.float32)
            if frame.format.is_planar:   # (채널, 샘플)
                a = a.mean(axis=0)
            else:                        # (1, 샘플×채널) 인터리브
                a = a.reshape(-1, len(frame.layout.channels)).mean(axis=1)
            if frame.format.name.startswith(("s16", "s32")):
                a /= float(np.iinfo(np.int16 if frame.format.name.startswith("s16") else np.int32).max)
            chunks.append(a.ravel())
    if not chunks:
        raise ValueError("오디오 프레임이 없습니다")
    return np.concatenate(chunks), int(sr)


def load_audio(data: bytes, filename: str = ""):
    """bytes → (mono float32, sr). soundfile → PyAV(m4a 등) → librosa → scipy 순으로 시도."""
    y = sr = None
    try:
        import soundfile as sf
        y, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    except Exception:
        y = None
    if y is None:
        try:
            y, sr = _load_av(data)
        except Exception:
            y = None
    if y is None:
        try:
            import librosa
            suffix = os.path.splitext(filename)[1] or ".bin"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
                f.write(data)
                path = f.name
            try:
                y, sr = librosa.load(path, sr=None, mono=True)
            finally:
                os.unlink(path)
        except Exception:
            y = None
    if y is None:
        from scipy.io import wavfile
        sr, y = wavfile.read(io.BytesIO(data))
        if y.dtype.kind == "i":
            y = y.astype(np.float32) / np.iinfo(y.dtype).max
        elif y.dtype.kind == "u":
            y = (y.astype(np.float32) - 128.0) / 128.0
        if y.ndim == 2:
            y = y.mean(axis=1)
    y = np.nan_to_num(np.asarray(y, dtype=np.float32))
    return y, int(sr)


def resample(y, sr, target):
    if sr == target:
        return y.astype(np.float32)
    g = gcd(int(sr), int(target))
    return resample_poly(y, target // g, sr // g).astype(np.float32)
