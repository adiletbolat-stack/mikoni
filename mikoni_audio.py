import io
import math
import threading

import numpy as np
import sounddevice as sd
import soundfile as sf
from scipy.signal import resample_poly

from mikoni_config import (
    BUFFER_SECONDS,
    INPUT_DEVICE_NAME,
    SILENCE_RMS_THRESHOLD,
    STT_SAMPLE_RATE,
)


class RingBuffer:
    def __init__(self, seconds: float, samplerate: int):
        self.size = int(seconds * samplerate)
        if self.size <= 0:
            raise ValueError("Размер аудиобуфера должен быть больше нуля")
        self.buf = np.zeros(self.size, dtype=np.float32)
        self.pos = 0
        self.filled = 0
        self.lock = threading.Lock()

    def write(self, mono: np.ndarray) -> None:
        n = len(mono)
        if n == 0:
            return
        with self.lock:
            if n >= self.size:
                self.buf[:] = mono[-self.size:]
                self.pos, self.filled = 0, self.size
                return
            end = self.pos + n
            if end <= self.size:
                self.buf[self.pos:end] = mono
            else:
                first = self.size - self.pos
                self.buf[self.pos:] = mono[:first]
                self.buf[:n - first] = mono[first:]
            self.pos = end % self.size
            self.filled = min(self.size, self.filled + n)

    def snapshot(self) -> np.ndarray:
        with self.lock:
            if self.filled < self.size:
                return self.buf[:self.filled].copy()
            return np.concatenate((self.buf[self.pos:], self.buf[:self.pos]))


def find_device(name_part: str, kind: str) -> int | None:
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    if not name_part:
        return None
    for idx, device in enumerate(sd.query_devices()):
        if name_part.lower() in device["name"].lower() and device[channels_key] > 0:
            return idx
    return -1


class AudioCapture:
    def __init__(self, device_name: str = INPUT_DEVICE_NAME):
        self.device_name = device_name
        self.ring: RingBuffer | None = None
        self.samplerate = 0
        self.stream: sd.InputStream | None = None

    @property
    def is_running(self) -> bool:
        return self.stream is not None and self.stream.active

    def start(self) -> None:
        if self.is_running:
            return
        input_id = find_device(self.device_name, "input")
        if input_id in (None, -1):
            raise RuntimeError(f"Устройство ввода '{self.device_name}' не найдено")

        info = sd.query_devices(input_id, "input")
        self.samplerate = int(info["default_samplerate"])
        channels = max(1, min(2, int(info["max_input_channels"])))
        ring = RingBuffer(BUFFER_SECONDS, self.samplerate)

        def callback(indata, frames, time_info, status):
            _ = (frames, time_info)
            if status:
                print(f"[Аудиоввод] {status}")
            ring.write(indata.mean(axis=1))

        stream = sd.InputStream(
            device=input_id,
            channels=channels,
            samplerate=self.samplerate,
            dtype="float32",
            callback=callback,
        )
        try:
            stream.start()
        except Exception:
            stream.close()
            raise
        self.ring = ring
        self.stream = stream

    def stop(self) -> None:
        stream, self.stream = self.stream, None
        self.ring = None
        if stream is not None:
            stream.stop()
            stream.close()

    def get_audio_bytes(self) -> io.BytesIO | None:
        if self.ring is None or self.samplerate <= 0:
            return None
        audio = self.ring.snapshot()
        if len(audio) < self.samplerate * 0.5:
            print("[Инфо] В буфере слишком мало звука.")
            return None

        rms = float(np.sqrt(np.mean(audio ** 2)))
        if rms < SILENCE_RMS_THRESHOLD:
            print(f"[Инфо] Тишина (уровень {rms:.4f}) — пропускаю.")
            return None

        divisor = math.gcd(STT_SAMPLE_RATE, self.samplerate)
        audio = resample_poly(
            audio, STT_SAMPLE_RATE // divisor, self.samplerate // divisor
        )
        peak = float(np.max(np.abs(audio)))
        if peak > 0:
            audio = audio / peak * 0.9

        wav_io = io.BytesIO()
        sf.write(
            wav_io,
            audio.astype(np.float32),
            STT_SAMPLE_RATE,
            format="WAV",
            subtype="PCM_16",
        )
        wav_io.seek(0)
        return wav_io
