import importlib
import importlib.metadata as _metadata
import sys
import threading
import tkinter as tk
from typing import Callable

# Older Resemblyzer releases still import pkg_resources on newer Python versions.
try:
    importlib.import_module("pkg_resources")
except ImportError:
    try:
        importlib.import_module("setuptools")
        importlib.import_module("pkg_resources")
    except ImportError:
        class _PkgResourcesCompatibility:
            @staticmethod
            def get_distribution(name):
                return _metadata.distribution(name)

        sys.modules["pkg_resources"] = _PkgResourcesCompatibility()

import customtkinter as ctk
import win32gui

from mikoni_audio import AudioCapture
from mikoni_config import (
    FALLBACK_COMMENT_PROMPT,
    FALLBACK_HOTKEYS_MAP,
    FULL_REPLY_PROMPT_CUSTOM,
    FULL_REPLY_PROMPT_DEFAULT,
    INSTANT_RESPONSE_PROMPT,
    INTONATIONS,
    RESPONSE_TYPES,
    SYSTEM_PROMPT,
    TARGETS,
    TEMPLATE_REPLY_PROMPT,
)
from mikoni_memory import MemoryStore
from mikoni_services import (
    GroqService,
    SpeechOutput,
    SpeechUnavailableError,
    VoiceProfileManager,
)
from mikoni_ui import HotkeyListener, MikoniApp, PopupInput


WINDOW_KEYWORDS = {
    "Dota 2": "Dota 2",
    "Counter-Strike 2": "Counter-Strike 2",
    "Minecraft": "Minecraft",
    "VALORANT": "Valorant",
    "Grand Theft Auto V": "GTA V",
    "Cyberpunk 2077": "Cyberpunk 2077",
    "Overwatch": "Overwatch",
    "League of Legends": "League of Legends",
    "Genshin Impact": "Genshin Impact",
    "Godot": "Godot Engine",
}


def detect_current_application() -> str:
    detected = "неизвестное приложение"

    def callback(hwnd, extra):
        nonlocal detected
        _ = extra
        if win32gui.IsWindowVisible(hwnd):
            title = win32gui.GetWindowText(hwnd)
            for keyword, label in WINDOW_KEYWORDS.items():
                if keyword in title:
                    detected = label

    try:
        win32gui.EnumWindows(callback, None)
    except Exception as error:
        print(f"[Окна] Ошибка сканирования заголовков: {error}")
    return detected


class MikoniAssistant:
    def __init__(self):
        self.memory = MemoryStore()
        self.audio = AudioCapture()
        self.groq = GroqService()
        self.profiles = VoiceProfileManager(self.memory)
        self.speech = SpeechOutput()
        self.ui: MikoniApp | None = None
        self.popup: PopupInput | None = None
        self.hotkey_listener: HotkeyListener | None = None
        self._busy = threading.Lock()
        self._state_lock = threading.Lock()
        self._rag_service_lock = threading.Lock()
        self._rag_service = None
        self._startup_cancel = threading.Event()
        self.is_running = False

    def bind_ui(self, ui: MikoniApp) -> None:
        self.ui = ui
        self.popup = PopupInput(ui, self.memory.player_names)

    def open_rag_demo(self) -> None:
        self._update_ui(self.ui.open_rag_window)

    def answer_rag(self, question: str, callback: Callable) -> None:
        def worker() -> None:
            try:
                if self._rag_service is None:
                    with self._rag_service_lock:
                        if self._rag_service is None:
                            from mikoni_rag_demo import RAGDemoService
                            self._rag_service = RAGDemoService.from_environment()
                result = self._rag_service.answer(question)
                self._update_ui(callback, result, None)
            except Exception as error:
                self._update_ui(callback, None, f"{type(error).__name__}: {error}")

        threading.Thread(target=worker, daemon=True, name="MikoniRAGQuery").start()

    def _update_ui(self, callback: Callable, *args) -> None:
        if self.ui is None:
            return
        try:
            self.ui.after(0, lambda: callback(*args))
        except tk.TclError as error:
            print(f"[Интерфейс] Не удалось обновить состояние окна: {error}")

    def _set_status(self, text: str, color: str) -> None:
        self._update_ui(self.ui.set_status, text, color)

    def toggle(self) -> None:
        with self._state_lock:
            running = self.is_running
            if not running:
                self.is_running = True
                startup_cancel = threading.Event()
                self._startup_cancel = startup_cancel
        if running:
            self.stop()
            return
        self._set_status("Статус: Инициализация...", "orange")
        self._update_ui(self.ui.set_running_controls, True)
        threading.Thread(
            target=self._initialize, args=(startup_cancel,), daemon=True
        ).start()

    def _initialize(self, startup_cancel: threading.Event) -> None:
        try:
            self.groq.initialize()
            if startup_cancel.is_set():
                return
            self.profiles.initialize()
            if startup_cancel.is_set():
                return
            self.speech.initialize()
            if startup_cancel.is_set():
                return
            self.audio.start()
            if startup_cancel.is_set():
                self.audio.stop()
                return
            callbacks = {
                100: self.start_full_chain,
                101: self.start_memory_update,
                102: lambda: self.run_guarded(self.fallback_comment, 102),
                103: lambda: self.run_guarded(self.fallback_comment, 103),
                104: lambda: self.run_guarded(self.fallback_comment, 104),
                105: self.start_say_chain,
                106: self.start_template_chain,
                107: self.start_instant_response,
            }
            listener = HotkeyListener(callbacks)
            listener.start()
            with self._state_lock:
                cancelled = not self.is_running
                if not cancelled:
                    self.hotkey_listener = listener
            if cancelled:
                listener.stop()
                self.audio.stop()
                return
            self._set_status("Статус: Активен (слушает хоткеи)", "green")
        except Exception as error:
            if startup_cancel.is_set():
                self.audio.stop()
                return
            print(f"[Ошибка запуска]: {error}")
            self.audio.stop()
            with self._state_lock:
                self.is_running = False
            self._set_status(f"Ошибка запуска: {error}", "red")
            self._update_ui(self.ui.set_running_controls, False)

    def stop(self, update_ui: bool = True) -> None:
        with self._state_lock:
            self._startup_cancel.set()
            was_running = self.is_running
            self.is_running = False
        listener, self.hotkey_listener = self.hotkey_listener, None
        if listener is not None:
            listener.stop()
        self.audio.stop()
        if was_running and update_ui:
            self._set_status("Статус: Выключен", "gray")
            self._update_ui(self.ui.set_running_controls, False)

    def calibrate_friend_voice(self) -> None:
        name = self.ui.name_entry.get().strip()
        if not name:
            self._set_status("Введите имя собеседника", "orange")
            return
        if not self.is_running or not self.audio.is_running:
            self._set_status("Сначала запустите Микони", "orange")
            return

        # Извлекаем аудио и сразу сбрасываем буфер
        wav_io = self.audio.get_audio_bytes()
        if hasattr(self.audio, "clear"):
            self.audio.clear()

        if not wav_io:
            self._set_status("В буфере нет звука", "orange")
            return

        def calibrate() -> None:
            self._set_status(f"Анализ голоса «{name}»...", "cyan")
            success = self.profiles.save_profile(name, wav_io)
            if success:
                self._set_status(f"Профиль «{name}» сохранён", "green")
            else:
                self._set_status("Ошибка калибровки", "red")

        threading.Thread(target=calibrate, daemon=True).start()

    def run_guarded(self, job: Callable, *args) -> None:
        def worker() -> None:
            if not self._busy.acquire(blocking=False):
                print("[Инфо] Микони уже обрабатывает запрос.")
                return
            try:
                job(*args)
            except Exception as error:
                print(f"[Ошибка выполнения]: {error}")
            finally:
                self._busy.release()

        threading.Thread(target=worker, daemon=True).start()

    def _log_event(self, text: str) -> None:
        if self.ui is None:
            return
        try:
            self.ui.append_log(f"[{threading.current_thread().name}] {text}\n")
        except Exception:
            pass

    def _ask_llm(
        self,
        user_prompt: str,
        history_note: str | None = None,
        memory_query: str | None = None,
    ) -> str | None:
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT
                + self.memory.format_for_prompt(memory_query or user_prompt),
            }
        ]
        messages.extend(self.memory.snapshot_history())
        messages.append({"role": "user", "content": user_prompt})
        prompt_dump = "\n".join(
            f"[{message['role']}]: {message['content']}" for message in messages
        )
        self._log_event(f"[PROMPT]\n{prompt_dump}\n[END_PROMPT]")
        answer = self.groq.chat(messages)
        if answer:
            self.memory.remember_exchange(history_note or user_prompt, answer)
            self.memory.trigger_compression_if_needed(self.groq.chat)
            exchange = (
                f"Собеседник/контекст: {history_note or user_prompt}\n"
                f"Микони: {answer}"
            )
            threading.Thread(
                target=self.memory.add_fact,
                args=(exchange,),
                kwargs={"metadata": {"type": "episodic_exchange"}},
                daemon=True,
                name="VectorMemoryWrite",
            ).start()
        return answer

    def _speak_answer(self, answer: str | None) -> None:
        if not answer:
            return

        print(f"[Микони]: {answer}")
        
        # Защита от захвата речи ИИ микрофоном (Loopback Suppression)
        if hasattr(self.audio, "pause"):
            self.audio.pause()

        try:
            self.speech.speak(answer)
        except SpeechUnavailableError:
            message = "Озвучивание временно недоступно. Попробуйте позже."
            print(f"[Озвучивание] {message}")
            self._log_event(f"[Озвучивание] {message}")
        finally:
            if hasattr(self.audio, "resume"):
                self.audio.resume()
            # Очищаем буфер после окончания воспроизведения для устранения эхо-хвостов
            if hasattr(self.audio, "clear"):
                self.audio.clear()

    def start_say_chain(self) -> None:
        self.run_guarded(self._say_chain)

    def _say_chain(self) -> None:
        print("\n[Alt+T] Режим «Просто сказать»...")
        text, _, cancelled = self.popup.show()
        if cancelled or not text:
            print("[Отмена / Пусто] Озвучка отменена.")
            return
        print(f"[Прямая речь]: {text}")
        self._speak_answer(text)

    def start_template_chain(self) -> None:
        self.run_guarded(self._template_chain)

    def start_instant_response(self) -> None:
        self.run_guarded(self._instant_response)

    def _instant_response(self) -> None:
        print("\n[Alt+\\] Моментальный ответ без всплывающего окна...")
        
        # Получаем аудио и СРАЗУ очищаем буфер
        wav_io = self.audio.get_audio_bytes()
        if hasattr(self.audio, "clear"):
            self.audio.clear()

        if not wav_io:
            print("[Моментальный ответ] В буфере нет звука.")
            return

        # Идентификация спикера по эмбеддингам голоса
        detected_speaker = self.profiles.identify_speaker(wav_io)
        if detected_speaker and detected_speaker not in ("", "неизвестный", "можно занести новый профиль"):
            speaker_prefix = f"Собеседник {detected_speaker} сказал"
            log_speaker = detected_speaker
        else:
            speaker_prefix = "Собеседник сказал"
            log_speaker = "Неизвестный"

        heard = self.groq.transcribe(wav_io)
        if not heard:
            print("[Моментальный ответ] Не удалось распознать речь.")
            return

        print(f"\n[{log_speaker}]: {heard}")
        prompt = INSTANT_RESPONSE_PROMPT.format(
            speaker_prefix=speaker_prefix,
            heard=heard,
        )
        self._speak_answer(
            self._ask_llm(
                prompt,
                history_note=f"{speaker_prefix}: {heard}",
                memory_query=heard,
            )
        )

    def _template_chain(self) -> None:
        print("\n[Alt+Y] Режим «Генерация по шаблону»...")
        text, chain, cancelled = self.popup.show()
        if cancelled or not text:
            print("[Отмена / Пусто] Запрос отменен.")
            return
        self._process_template(text, chain)

    def _format_modifiers(self, chain: list[str]) -> str:
        modifiers = []
        if chain[0] in INTONATIONS:
            modifiers.append(f"эмоция: {INTONATIONS[chain[0]]}")
        if chain[1] in RESPONSE_TYPES:
            modifiers.append(f"тип ответа: {RESPONSE_TYPES[chain[1]]}")
        if chain[3] in TARGETS:
            modifiers.append(f"адресат: {TARGETS[chain[3]]}")
        return (
            "Учитывай следующие пожелания: " + ", ".join(modifiers) + "."
            if modifiers else ""
        )

    def _process_template(self, text: str, chain: list[str]) -> None:
        speaker = chain[2]
        speaker_note = f" Это связано с собеседником «{speaker}»." if speaker else ""
        modifiers = self._format_modifiers(chain)
        prompt = TEMPLATE_REPLY_PROMPT.format(
            text=text,
            speaker_note=speaker_note,
            modifiers=modifiers,
        ).strip()
        print(f"[Промпт по шаблону]: {prompt}")
        self._speak_answer(
            self._ask_llm(
                prompt,
                history_note=f"Идея для ответа: {text}",
                memory_query=text,
            )
        )

    def start_full_chain(self) -> None:
        self.run_guarded(self._full_chain)

    def _full_chain(self) -> None:
        print("\n[Alt+R] Захват аудио...")
        
        # Получаем аудио и СРАЗУ очищаем буфер
        wav_io = self.audio.get_audio_bytes()
        if hasattr(self.audio, "clear"):
            self.audio.clear()

        if not wav_io:
            return
        detected_speaker = self.profiles.identify_speaker(wav_io)
        text, chain, cancelled = self.popup.show(default_speaker=detected_speaker)
        if cancelled:
            print("[Отмена] Запрос отменен.")
            return
        self._process_full_reply(text, chain, wav_io)

    def _process_full_reply(
        self, custom_text: str, chain: list[str], wav_io
    ) -> None:
        heard = self.groq.transcribe(wav_io)
        if not heard:
            return
        print(f"\n[Собеседник]: {heard}")
        speaker = chain[2]
        if speaker in ("", "неизвестный", "можно занести новый профиль"):
            speaker_prefix = "Собеседник сказал"
        else:
            speaker_prefix = f"Собеседник {speaker} сказал"
        modifiers = self._format_modifiers(chain)
        if custom_text:
            prompt = FULL_REPLY_PROMPT_CUSTOM.format(
                speaker_prefix=speaker_prefix,
                heard=heard,
                custom_text=custom_text,
                modifiers=modifiers,
            )
            history_note = f"{speaker_prefix}: {heard} (идея ответа: {custom_text})"
        else:
            prompt = FULL_REPLY_PROMPT_DEFAULT.format(
                speaker_prefix=speaker_prefix,
                heard=heard,
                modifiers=modifiers,
            )
            history_note = f"{speaker_prefix}: {heard}"
        self._speak_answer(
            self._ask_llm(
                prompt.strip(),
                history_note=history_note,
                memory_query=heard,
            )
        )

    def start_memory_update(self) -> None:
        self.memory.start_update(self.groq.chat)

    def fallback_comment(self, hotkey_id: int) -> None:
        context = FALLBACK_HOTKEYS_MAP[hotkey_id]
        application = detect_current_application()
        prompt = FALLBACK_COMMENT_PROMPT.format(
            context=context,
            application=application,
        )
        self._speak_answer(
            self._ask_llm(
                prompt,
                history_note=f"Наблюдение в приложении {application}: {context}",
                memory_query=f"{context}. Приложение: {application}",
            )
        )


def main() -> None:
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    controller = MikoniAssistant()
    application = MikoniApp(controller)
    application.mainloop()


if __name__ == "__main__":
    main()
