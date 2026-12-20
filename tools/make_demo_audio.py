"""데모/테스트용 합성 '부분 딥페이크' 음성 생성 (실제 음성 아님).

0.0–3.2s : '실제' 흉내 — F0 지터·비브라토, 숨 잡음, 전 대역(~20 kHz) 하모닉, 방 잡음
3.2–3.5s : 쉼(방 잡음)
3.5–6.5s : '합성' 흉내 — 매끈한 F0, 11 kHz 대역 제한, 5.2 kHz 정상 톤 아티팩트, 음절 사이 디지털 무음
"""
import sys

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 44100


def voiced(dur, f0_fn, max_harm_hz, rng, breath=0.0):
    n = int(dur * SR)
    t = np.arange(n) / SR
    f0 = f0_fn(t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    y = np.zeros(n)
    for k in range(1, 200):
        mask = (k * f0) < max_harm_hz
        if not mask.any():
            break
        # 대략적인 포먼트 강조 (500, 1500, 2500 Hz)
        fk = k * f0
        gain = (1.0 / k) * (1 + 1.5 * np.exp(-((fk - 500) / 200) ** 2)
                            + 1.0 * np.exp(-((fk - 1500) / 300) ** 2)
                            + 0.6 * np.exp(-((fk - 2500) / 400) ** 2))
        y += mask * gain * np.sin(k * phase)
    # 음절 엔벨로프 (~4 Hz)
    env = 0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t - np.pi / 2)
    y *= env
    if breath > 0:
        sos = butter(4, 3000, "hp", fs=SR, output="sos")
        y += breath * sosfilt(sos, rng.standard_normal(n)) * env
    return y, env


def make(path):
    rng = np.random.default_rng(7)
    # '실제': 50 Hz 이하로 저역통과한 랜덤 지터 + 비브라토
    jit = rng.standard_normal(int(3.2 * SR))
    jit = sosfilt(butter(2, 40, fs=SR, output="sos"), jit)
    jit = jit / (np.std(jit) + 1e-9) * 0.018
    real, _ = voiced(3.2, lambda t: 125 * (1 + 0.08 * np.sin(2 * np.pi * 0.9 * t) + jit[: len(t)]),
                     20000, rng, breath=0.08)
    pause = np.zeros(int(0.3 * SR))
    fake, env = voiced(3.0, lambda t: 150 + 6 * np.sin(2 * np.pi * 0.4 * t), 11000, rng)
    tt = np.arange(len(fake)) / SR
    fake += 0.12 * (np.sin(2 * np.pi * 5200 * tt) + 0.6 * np.sin(2 * np.pi * 5450 * tt)) * env
    # 음절 사이를 완전한 디지털 무음으로 (합성 후 게이팅 흉내)
    fake[env < 0.2] = 0.0
    # 11 kHz 브릭월 (22.05 kHz 생성 후 업샘플링 흉내)
    sos = butter(12, 10800, "lp", fs=SR, output="sos")
    fake = sosfilt(sos, fake)
    fake[np.abs(fake) < 1e-6] = 0.0

    y = np.concatenate([real, pause, fake, np.zeros(int(0.4 * SR))])
    # 방 잡음은 '실제' 부분과 쉼에만
    room = rng.standard_normal(len(y)) * 10 ** (-58 / 20)
    room[len(real) + len(pause):] = 0
    y = y + room
    y = 0.6 * y / np.max(np.abs(y))
    wavfile.write(path, SR, (y * 32767).astype(np.int16))
    return path


if __name__ == "__main__":
    print(make(sys.argv[1] if len(sys.argv) > 1 else "demo_partial_fake.wav"))
