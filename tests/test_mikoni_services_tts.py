from __future__ import annotations

import asyncio
import logging
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

import aiohttp

from mikoni import MikoniAssistant
from mikoni_config import TTS_PITCH, TTS_RATE, TTS_VOICE
from mikoni_services import (
    SpeechOutput,
    SpeechRequestError,
    SpeechUnavailableError,
)


def handshake_error(status: int, message: str = "temporary handshake failure") -> Exception:
    return aiohttp.WSServerHandshakeError(
        request_info=None,
        history=(),
        status=status,
        message=message,
        headers=None,
    )


class SpeechOutputRetryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.speech = SpeechOutput()

    @staticmethod
    def communicate_factory(outcomes):
        calls = []

        def communicate(text, voice, *, rate, pitch):
            attempt = len(calls) + 1
            calls.append((text, voice, rate, pitch))
            outcome = outcomes[attempt - 1]

            async def stream():
                if isinstance(outcome, Exception):
                    raise outcome
                yield {"type": "audio", "data": outcome}

            return SimpleNamespace(stream=stream)

        return communicate, calls

    def test_handshake_403_retries_once_then_succeeds_with_same_settings(self) -> None:
        communicate, calls = self.communicate_factory(
            [handshake_error(403), b"audio-data"]
        )
        with (
            patch("mikoni_services.edge_tts.Communicate", side_effect=communicate),
            patch("mikoni_services.asyncio.sleep", new_callable=AsyncMock) as sleep,
            self.assertLogs("mikoni_services", level=logging.WARNING) as logs,
        ):
            audio = asyncio.run(self.speech.synthesize("same response"))

        self.assertEqual(audio, b"audio-data")
        self.assertEqual(
            calls,
            [
                ("same response", TTS_VOICE, TTS_RATE, TTS_PITCH),
                ("same response", TTS_VOICE, TTS_RATE, TTS_PITCH),
            ],
        )
        self.assertEqual(sleep.await_args_list, [call(1)])
        self.assertIn("WSServerHandshakeError", "\n".join(logs.output))
        self.assertIn("status=403", "\n".join(logs.output))
        self.assertIn("attempt=1/3", "\n".join(logs.output))
        self.assertNotIn("wss://", "\n".join(logs.output))

    def test_temporary_failure_stops_after_two_retries_and_is_user_visible(self) -> None:
        communicate, calls = self.communicate_factory(
            [
                handshake_error(403, "wss://secret.example/path?token=secret"),
                handshake_error(503),
                handshake_error(403),
            ]
        )
        with (
            patch("mikoni_services.edge_tts.Communicate", side_effect=communicate),
            patch("mikoni_services.asyncio.sleep", new_callable=AsyncMock) as sleep,
            self.assertLogs("mikoni_services", level=logging.WARNING) as logs,
        ):
            with self.assertRaises(SpeechUnavailableError):
                asyncio.run(self.speech.synthesize("already generated answer"))

        self.assertEqual(len(calls), 3)
        self.assertEqual(sleep.await_args_list, [call(1), call(2)])
        log_output = "\n".join(logs.output)
        self.assertIn("attempt=3/3", log_output)
        self.assertNotIn("secret.example", log_output)
        self.assertNotIn("token=secret", log_output)

    def test_unrelated_and_nonretryable_handshake_errors_are_not_retried(self) -> None:
        error = ValueError("invalid synthesis options")
        communicate, calls = self.communicate_factory([error])
        with (
            patch("mikoni_services.edge_tts.Communicate", side_effect=communicate),
            patch("mikoni_services.asyncio.sleep", new_callable=AsyncMock) as sleep,
        ):
            with self.assertRaises(ValueError):
                asyncio.run(self.speech.synthesize("request"))
        self.assertEqual(len(calls), 1)
        sleep.assert_not_awaited()

    def test_invalid_http_handshake_is_logged_safely_without_retry(self) -> None:
        communicate, calls = self.communicate_factory(
            [handshake_error(400, "wss://secret.example/path?token=secret")]
        )
        with (
            patch("mikoni_services.edge_tts.Communicate", side_effect=communicate),
            patch("mikoni_services.asyncio.sleep", new_callable=AsyncMock) as sleep,
            self.assertLogs("mikoni_services", level=logging.ERROR) as logs,
        ):
            with self.assertRaises(SpeechRequestError):
                asyncio.run(self.speech.synthesize("invalid request"))

        self.assertEqual(len(calls), 1)
        sleep.assert_not_awaited()
        output = "\n".join(logs.output)
        self.assertIn("WSServerHandshakeError", output)
        self.assertIn("status=400", output)
        self.assertIn("attempt=1/3", output)
        self.assertNotIn("secret.example", output)
        self.assertNotIn("token=secret", output)


class AssistantTtsFailureTests(unittest.TestCase):
    def test_edge_tts_exhaustion_does_not_escape_or_skip_audio_cleanup(self) -> None:
        events = []

        class Audio:
            def pause(self):
                events.append("pause")

            def resume(self):
                events.append("resume")

            def clear(self):
                events.append("clear")

        assistant = MikoniAssistant.__new__(MikoniAssistant)
        assistant.audio = Audio()
        assistant.speech = Mock(
            speak=Mock(side_effect=SpeechUnavailableError("temporary failure"))
        )
        assistant.ui = None

        with patch("builtins.print") as output:
            assistant._speak_answer("already generated answer")

        self.assertEqual(events, ["pause", "resume", "clear"])
        self.assertIn(
            "Озвучивание временно недоступно",
            " ".join(str(call.args) for call in output.call_args_list),
        )
        assistant.speech.speak.assert_called_once_with("already generated answer")


if __name__ == "__main__":
    unittest.main()
