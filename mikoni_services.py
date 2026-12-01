import asyncio
import io
import logging
import os
import pickle
import re
import threading

import aiohttp
import edge_tts
import numpy as np
import sounddevice as sd
import soundfile as sf
from groq import Groq
from scipy.signal import resample_poly

from mikoni_audio import find_device
from mikoni_config import (
    GROQ_API_KEY,
    LLM_MODELS,
    OUTPUT_DEVICE_NAME,
    STT_MODEL,
    THINK_RE,
    TTS_PITCH,
    TTS_RATE,
    TTS_VOICE,
    VOICE_PROFILES_FILE,
    WHISPER_HALLUCINATIONS,
)

_logger = logging.getLogger(__name__)
_TTS_RETRY_DELAYS = (1, 2)


class SpeechUnavailableError(RuntimeError):
    """Raised when Edge TTS remains temporarily unavailable after bounded retries."""


class SpeechRequestError(RuntimeError):
    """Raised for a non-retryable Edge TTS HTTP response without exposing its URL."""


def _is_retryable_tts_error(error: Exception) -> bool:
    if isinstance(error, aiohttp.WSServerHandshakeError):
        status = error.status
        return status in {403, 408, 429} or (
            status is not None and status >= 500
        )
    return isinstance(
        error,
        (
            aiohttp.ClientConnectionError,
            aiohttp.ClientPayloadError,
            asyncio.TimeoutError,
        ),
    )


class GroqService:
    def __init__(self):
        self.client: Groq | None = None
        self.active_models: list[str] = []

    def initialize(self) -> None:
        if not GROQ_API_KEY:
            raise RuntimeError(
                "Не задан GROQ_API_KEY. Добавьте ключ в переменные среды Windows."
            )
        self.client = Groq(api_key=GROQ_API_KEY, timeout=30.0, max_retries=1)
        try:
            available = {model.id for model in self.client.models.list().data}
        except Exception as error:
            print(f"[Groq] Не удалось получить список моделей: {error}")
            self.active_models = list(LLM_MODELS)
            return
        self.active_models = [model for model in LLM_MODELS if model in available]
        if not self.active_models:
            raise RuntimeError(
                "Ни одна настроенная модель LLM недоступна для этого API-ключа."
            )

    def transcribe(self, wav_io: io.BytesIO) -> str | None:
        if self.client is None:
            raise RuntimeError("Сервис Groq не инициализирован")
        wav_io.seek(0)
        result = self.client.audio.transcriptions.create(
            file=("audio.wav", wav_io.getvalue()),
            model=STT_MODEL,
            language="ru",
            response_format="json",
            temperature=0.0,
        )
        text = (result.text or "").strip()
        low = text.lower()
        if (
            len(re.sub(r"\W", "", text)) < 2
            or any(hallucination in low for hallucination in WHISPER_HALLUCINATIONS)
        ):
            print(f"[Инфо] Речь не распознана (получено: {text!r}).")
            return None
        return text

    def chat(
        self, messages: list[dict[str, str]], temperature: float = 0.8,
        max_tokens: int = 512
    ) -> str | None:
        if self.client is None:
            raise RuntimeError("Сервис Groq не инициализирован")
        for model in self.active_models:
            try:
                completion = self.client.chat.completions.create(
                    model=model,
                    messages=messages,
                    temperature=temperature,
                    max_completion_tokens=max_tokens,
                )
                text = completion.choices[0].message.content or ""
                text = THINK_RE.sub("", text)
                if "<think>" in text.lower():
                    text = ""
                text = text.strip()
                if text:
                    return text
            except Exception as error:
                print(f"[Предупреждение] Модель {model} недоступна: {error}")
        return None


class VoiceProfileManager:
    def __init__(self, memory, path: str = VOICE_PROFILES_FILE):
        self.memory = memory
        self.path = path
        self.encoder = None
        self.profiles: dict = {}
        self.lock = threading.Lock()

    def initialize(self) -> None:
        if self.encoder is None:
            from resemblyzer import VoiceEncoder
            print("[Биометрия] Инициализация энкодера голоса (CPU)...")
            self.encoder = VoiceEncoder(device="cpu")
        if os.path.exists(self.path):
            try:
                with open(self.path, "rb") as file:
                    loaded = pickle.load(file)
                if not isinstance(loaded, dict):
                    raise ValueError("Файл профилей должен содержать словарь")
                with self.lock:
                    self.profiles = loaded
                print(f"[Биометрия] Загружено профилей голосов: {len(loaded)}")
            except Exception as error:
                print(f"[Ошибка загрузки профилей голоса]: {error}")

    def save_profile(self, name: str, wav_bytes: io.BytesIO) -> bool:
        if self.encoder is None:
            raise RuntimeError("Энкодер голоса не инициализирован")
        try:
            from resemblyzer import preprocess_wav
            wav_bytes.seek(0)
            data, samplerate = sf.read(wav_bytes, dtype="float32")
            wav = preprocess_wav(data, source_sr=samplerate)
            embedding = self.encoder.embed_utterance(wav)
            with self.lock:
                updated = dict(self.profiles)
                updated[name] = embedding
                temporary_path = self.path + ".tmp"
                try:
                    with open(temporary_path, "wb") as file:
                        pickle.dump(updated, file)
                    os.replace(temporary_path, self.path)
                finally:
                    if os.path.exists(temporary_path):
                        os.remove(temporary_path)
                self.profiles = updated
            print(f"[Биометрия] Слепок голоса для '{name}' сохранен!")
            self.memory.ensure_player(name)
            return True
        except Exception as error:
            print(f"[Ошибка создания профиля голоса]: {error}")
            return False

    def identify_speaker(self, wav_bytes: io.BytesIO) -> str | None:
        if self.encoder is None:
            return None
        with self.lock:
            profiles = dict(self.profiles)
        if not profiles:
            return None
        try:
            from resemblyzer import preprocess_wav
            wav_bytes.seek(0)
            data, samplerate = sf.read(wav_bytes, dtype="float32")
            wav = preprocess_wav(data, source_sr=samplerate)
            current = self.encoder.embed_utterance(wav)
            best_match, highest_score = None, 0.0
            for name, profile in profiles.items():
                denominator = np.linalg.norm(current) * np.linalg.norm(profile)
                if denominator == 0:
                    continue
                similarity = float(np.dot(current, profile) / denominator)
                if similarity > highest_score:
                    highest_score, best_match = similarity, name
            if highest_score >= 0.73:
                print(
                    f"[Биометрия] Голос распознан: {best_match} "
                    f"(Сходство: {highest_score:.2f})"
                )
                return best_match
            print(f"[Биометрия] Неизвестный голос (Макс. сходство: {highest_score:.2f})")
        except Exception as error:
            print(f"[Ошибка автоопределения голоса]: {error}")
        return None


class SpeechOutput:
    def __init__(self, device_name: str = OUTPUT_DEVICE_NAME):
        self.device_name = device_name
        self.device_id: int | None = None

    def initialize(self) -> None:
        self.device_id = find_device(self.device_name, "output")
        if self.device_id in (None, -1):
            raise RuntimeError(f"Выходное устройство '{self.device_name}' не найдено")

    async def synthesize(self, text: str) -> bytes:
        for attempt in range(len(_TTS_RETRY_DELAYS) + 1):
            try:
                communicate = edge_tts.Communicate(
                    text, TTS_VOICE, rate=TTS_RATE, pitch=TTS_PITCH
                )
                chunks = []
                async for chunk in communicate.stream():
                    if chunk["type"] == "audio":
                        chunks.append(chunk["data"])
                return b"".join(chunks)
            except Exception as error:
                if not _is_retryable_tts_error(error):
                    if isinstance(error, aiohttp.ClientResponseError):
                        _logger.error(
                            "Edge TTS request rejected: exception=%s status=%s "
                            "attempt=%s/%s retrying=false",
                            type(error).__name__,
                            error.status,
                            attempt + 1,
                            len(_TTS_RETRY_DELAYS) + 1,
                        )
                        raise SpeechRequestError(
                            "Edge TTS rejected the synthesis request "
                            f"(HTTP status {error.status})"
                        ) from None
                    raise

                status = getattr(error, "status", None)
                retrying = attempt < len(_TTS_RETRY_DELAYS)
                _logger.warning(
                    "Edge TTS temporary failure: exception=%s status=%s "
                    "attempt=%s/%s retrying=%s",
                    type(error).__name__,
                    status,
                    attempt + 1,
                    len(_TTS_RETRY_DELAYS) + 1,
                    retrying,
                )
                if not retrying:
                    raise SpeechUnavailableError(
                        "Edge TTS is temporarily unavailable"
                    ) from None
                await asyncio.sleep(_TTS_RETRY_DELAYS[attempt])
        raise SpeechUnavailableError("Edge TTS is temporarily unavailable")

    def play_bytes(self, mp3_bytes: bytes) -> None:
        if self.device_id is None:
            raise RuntimeError("Выходное аудиоустройство не инициализировано")
        data, samplerate = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
        try:
            sd.play(data, samplerate, device=self.device_id)
            sd.wait()
        except sd.PortAudioError:
            device_rate = int(sd.query_devices(self.device_id)["default_samplerate"])
            import math
            divisor = math.gcd(device_rate, samplerate)
            data = resample_poly(
                data,
                device_rate // divisor,
                samplerate // divisor,
                axis=0,
            ).astype(np.float32)
            sd.play(data, device_rate, device=self.device_id)
            sd.wait()

    def speak(self, text: str) -> None:
        audio = asyncio.run(self.synthesize(text))
        if audio:
            self.play_bytes(audio)
