import ctypes
import io
import sys
import threading
import tkinter as tk
from collections import deque
from ctypes import wintypes
from typing import Callable

import customtkinter as ctk

MOD_ALT = 0x0001
HOTKEYS = {
    100: 0x52,  # Alt+R
    101: 0x4D,  # Alt+M
    102: 0x31,  # Alt+1
    103: 0x32,  # Alt+2
    104: 0x33,  # Alt+3
    105: 0x54,  # Alt+T
    106: 0x59,  # Alt+Y
    107: 0xDC,  # Alt+\
}
WM_HOTKEY = 0x0312
WM_QUIT = 0x0012
PM_NOREMOVE = 0x0000


class HotkeyListener(threading.Thread):
    def __init__(self, callbacks: dict[int, Callable[[], None]]):
        super().__init__(daemon=True)
        self.callbacks = callbacks
        self._ready = threading.Event()
        self._thread_id: int | None = None
        self._start_error: Exception | None = None

    def start(self) -> None:
        super().start()
        self._ready.wait()
        if self._start_error is not None:
            raise self._start_error

    def run(self) -> None:
        user32 = ctypes.windll.user32
        self._thread_id = threading.get_native_id()
        msg = wintypes.MSG()
        user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_NOREMOVE)
        registered = []
        try:
            for hotkey_id, virtual_key in HOTKEYS.items():
                if not user32.RegisterHotKey(None, hotkey_id, MOD_ALT, virtual_key):
                    raise OSError(
                        ctypes.get_last_error(),
                        f"Не удалось зарегистрировать горячую клавишу с ID {hotkey_id}",
                    )
                registered.append(hotkey_id)
            self._ready.set()
            while True:
                result = user32.GetMessageW(ctypes.byref(msg), None, 0, 0)
                if result == -1:
                    raise ctypes.WinError(ctypes.get_last_error())
                if result == 0:
                    break
                if msg.message == WM_HOTKEY:
                    callback = self.callbacks.get(msg.wParam)
                    if callback is not None:
                        callback()
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception as error:
            self._start_error = error
            self._ready.set()
            if len(registered) == len(HOTKEYS):
                print(f"[Горячие клавиши] Ошибка цикла сообщений: {error}")
        finally:
            for hotkey_id in registered:
                user32.UnregisterHotKey(None, hotkey_id)

    def stop(self) -> None:
        if self._thread_id is not None and self.is_alive():
            ctypes.windll.user32.PostThreadMessageW(self._thread_id, WM_QUIT, 0, 0)


class PopupInput:
    def __init__(self, root: tk.Misc, player_names: Callable[[], list[str]]):
        self.root = root
        self.player_names = player_names

    def show(self, default_speaker: str | None = None) -> tuple[str, list[str], bool]:
        result: dict = {"text": "", "chain": ["", "", "", ""], "cancelled": True}
        completed = threading.Event()

        def build_ui() -> None:
            popup = tk.Toplevel(self.root)
            popup.title("Микони: Шаблон")
            popup.attributes("-topmost", True)
            popup.overrideredirect(True)
            popup.configure(bg="#1e1e2e")
            width, height = 700, 250
            x = (popup.winfo_screenwidth() // 2) - width // 2
            y = (popup.winfo_screenheight() // 2) - height // 2
            popup.geometry(f"{width}x{height}+{x}+{y}")
            selected_values = ["", "", default_speaker or "", ""]

            tk.Label(
                popup,
                text="Текст ответа / Идея (опционально):",
                fg="#cdd6f4",
                bg="#1e1e2e",
                font=("Arial", 9, "bold"),
            ).pack(anchor="w", padx=10, pady=(6, 0))
            entry = tk.Entry(
                popup,
                bg="#313244",
                fg="#ffffff",
                insertbackground="white",
                font=("Arial", 10),
                relief="flat",
            )
            entry.pack(fill="x", padx=10, pady=3)

            columns_frame = tk.Frame(popup, bg="#1e1e2e")
            columns_frame.pack(fill="both", expand=True, padx=6, pady=2)
            chatter_options = [(name, name) for name in self.player_names()]
            chatter_options.extend((("Анон", "неизвестный"), ("Новый", "можно занести новый профиль")))
            columns = [
                ("1. Интонация", [("Злость", "1"), ("Ирония", "2"), ("Энергия", "3"), ("Спокойствие", "4")]),
                ("2. Тип ответа", [("Согласие", "1"), ("Критика", "2"), ("Вопрос", "3"), ("Совет", "4"), ("Инфо", "5")]),
                ("3. Кто сказал", chatter_options),
                ("4. Кому", [("Всем", "2"), ("Оппоненту", "3"), ("Себе", "4")]),
            ]
            for col_idx, (title, options) in enumerate(columns):
                col_frame = tk.Frame(columns_frame, bg="#181825", bd=1, relief="solid")
                col_frame.grid(row=0, column=col_idx, sticky="nsew", padx=2, pady=1)
                columns_frame.grid_columnconfigure(col_idx, weight=1)
                tk.Label(
                    col_frame, text=title, fg="#89b4fa", bg="#181825",
                    font=("Arial", 8, "bold")
                ).pack(pady=2)
                buttons = {}
                for label, value in options:
                    preselected = col_idx == 2 and value == default_speaker
                    button = tk.Button(
                        col_frame,
                        text=label,
                        bg="#89b4fa" if preselected else "#313244",
                        fg="#11111b" if preselected else "#cdd6f4",
                        activebackground="#45475a",
                        activeforeground="#ffffff",
                        relief="flat",
                        font=("Arial", 7, "bold"),
                        cursor="hand2",
                        pady=1,
                    )
                    button.pack(fill="x", padx=2, pady=1)
                    buttons[value] = button

                for value, button in buttons.items():
                    button.configure(
                        command=self._toggle_choice(
                            selected_values, col_idx, value, buttons
                        )
                    )

            tk.Label(
                popup,
                text="[ \\ ] — Подтвердить   |   [ Esc ] — Отмена",
                fg="#a6adc8",
                bg="#1e1e2e",
                font=("Arial", 8),
            ).pack(pady=3)

            def finish(cancelled: bool) -> None:
                result["text"] = entry.get().strip()
                if result["text"].endswith("\\"):
                    result["text"] = result["text"][:-1].strip()
                result["chain"] = list(selected_values)
                result["cancelled"] = cancelled
                popup.destroy()
                completed.set()

            entry.bind("<backslash>", lambda *_: finish(False))
            popup.bind("<backslash>", lambda *_: finish(False))
            popup.bind("<Escape>", lambda *_: finish(True))
            popup.protocol("WM_DELETE_WINDOW", lambda: finish(True))
            entry.focus_force()

        self.root.after(0, build_ui)
        completed.wait()
        return result["text"], result["chain"], result["cancelled"]

    @staticmethod
    def _toggle_choice(selected: list[str], column: int, value: str, buttons: dict):
        def toggle() -> None:
            if selected[column] == value:
                selected[column] = ""
                buttons[value].configure(bg="#313244", fg="#cdd6f4")
                return
            selected[column] = value
            for button_value, button in buttons.items():
                active = button_value == value
                button.configure(
                    bg="#89b4fa" if active else "#313244",
                    fg="#11111b" if active else "#cdd6f4",
                )
        return toggle


class LogCollector:
    def __init__(self):
        self._buffer = deque(maxlen=8000)
        self._listeners: list[Callable[[str], None]] = []
        self._lock = threading.Lock()
        self._stdout = sys.stdout
        self._stderr = sys.stderr
        sys.stdout = self
        sys.stderr = self

    def subscribe(self, callback: Callable[[str], None]) -> None:
        self._listeners.append(callback)

    def append(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            for line in text.splitlines(True):
                self._buffer.append(line.rstrip("\r\n"))
                for listener in list(self._listeners):
                    listener(line.rstrip("\r\n"))

    def get_recent(self) -> str:
        with self._lock:
            return "\n".join(self._buffer)

    def write(self, text: str) -> int:
        if text:
            self.append(text)
            self._stdout.write(text)
        return len(text)

    def flush(self) -> None:
        if hasattr(self._stdout, "flush"):
            self._stdout.flush()


class LiveLogWindow(tk.Toplevel):
    def __init__(self, master: tk.Misc, collector: LogCollector):
        super().__init__(master)
        self.collector = collector
        self.title("Mikoni — живые логи")
        self.geometry("1000x600")
        self.configure(bg="#111827")
        self.minsize(700, 350)
        self.protocol("WM_DELETE_WINDOW", self.withdraw)

        self.text = tk.Text(
            self,
            bg="#111827",
            fg="#e5e7eb",
            wrap="word",
            font=("Consolas", 9),
            padx=8,
            pady=8,
            insertbackground="#ffffff",
        )
        self.text.pack(fill="both", expand=True, padx=8, pady=8)
        self.text.configure(state="disabled")
        self._initial_render()

    def _initial_render(self) -> None:
        self.append("[Логи] Окно открыто. Все принты и промпты будут выводиться здесь.")
        recent = self.collector.get_recent()
        if recent:
            self.append(recent)

    def append(self, text: str) -> None:
        if not text:
            return
        self.text.configure(state="normal")
        self.text.insert("end", text.rstrip("\r\n") + "\n")
        self.text.see("end")
        self.text.configure(state="disabled")


class MikoniApp(ctk.CTk):
    def __init__(self, controller):
        super().__init__()
        self.controller = controller
        self.log_collector = LogCollector()
        self.log_window: LiveLogWindow | None = None
        self.rag_window: ctk.CTkToplevel | None = None
        self.title("Mikoni Control Panel")
        self.geometry("420x510")
        self.resizable(False, False)
        self.title_label = ctk.CTkLabel(
            self, text="Mikoni AI Assistant", font=("Arial", 20, "bold")
        )
        self.title_label.pack(pady=15)
        self.status_label = ctk.CTkLabel(
            self, text="Статус: Выключен", text_color="gray", font=("Arial", 14)
        )
        self.status_label.pack(pady=5)
        self.toggle_btn = ctk.CTkButton(
            self,
            text="Запустить Микони",
            command=self.controller.toggle,
            height=40,
            font=("Arial", 14, "bold"),
        )
        self.toggle_btn.pack(pady=15)

        self.logs_btn = ctk.CTkButton(
            self,
            text="Открыть логи",
            command=self.toggle_log_window,
            height=32,
            font=("Arial", 12, "bold"),
            fg_color="#45475a",
            hover_color="#585b70",
        )
        self.logs_btn.pack(pady=(0, 12))

        self.rag_btn = ctk.CTkButton(
            self, text="Open Knowledge Assistant", command=self.controller.open_rag_demo,
            height=34, font=("Arial", 12, "bold"), fg_color="#2f6f5e",
            hover_color="#3b8973",
        )
        self.rag_btn.pack(pady=(0, 8))

        voice_frame = ctk.CTkFrame(self)
        voice_frame.pack(fill="x", padx=20, pady=10)
        ctk.CTkLabel(
            voice_frame, text="Калибровка голоса собеседника",
            font=("Arial", 12, "bold")
        ).pack(pady=(5, 2))
        self.name_entry = ctk.CTkEntry(
            voice_frame, placeholder_text="Имя собеседника", font=("Arial", 11)
        )
        self.name_entry.pack(fill="x", padx=10, pady=5)
        self.record_voice_btn = ctk.CTkButton(
            voice_frame,
            text="Записать голос (из буфера)",
            command=self.controller.calibrate_friend_voice,
            fg_color="#45475a",
            hover_color="#585b70",
        )
        self.record_voice_btn.pack(pady=(2, 8))
        ctk.CTkLabel(
            self,
            text=(
                "Alt+R — Ответить   |   Alt+Y — Шаблон + ИИ\n"
                "Alt+T — Прямая речь   |   Alt+M — Память\n"
                "Alt+\\ — Моментальный ответ   |   Alt+1 / Alt+2 / Alt+3 — Быстрые реакции"
            ),
            text_color="gray",
        ).pack(pady=10)
        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.controller.bind_ui(self)

    def set_status(self, text: str, color: str) -> None:
        self.status_label.configure(text=text, text_color=color)

    def set_running_controls(self, running: bool) -> None:
        if running:
            self.toggle_btn.configure(
                text="Остановить Микони", fg_color="darkred", hover_color="red"
            )
        else:
            self.toggle_btn.configure(
                text="Запустить Микони", fg_color=["#3B8ED0", "#1F6AA5"]
            )

    def toggle_log_window(self) -> None:
        if self.log_window is None or not self.log_window.winfo_exists():
            self.log_window = LiveLogWindow(self, self.log_collector)
            self.log_window.transient(self)
            self.log_window.focus_set()
            self.log_window.after(0, self._flush_pending_logs)
            return
        self.log_window.deiconify()
        self.log_window.focus_set()
        self._flush_pending_logs()

    def _flush_pending_logs(self) -> None:
        if self.log_window is None:
            return
        recent = self.log_collector.get_recent()
        if recent:
            self.log_window.append(recent)

    def append_log(self, text: str) -> None:
        if not text:
            return
        self.log_collector.append(text)
        if self.log_window is not None and self.log_window.winfo_exists():
            self.log_window.append(text)

    def open_rag_window(self) -> None:
        if self.rag_window is not None and self.rag_window.winfo_exists():
            self.rag_window.deiconify()
            self.rag_window.focus_set()
            return
        window = ctk.CTkToplevel(self)
        self.rag_window = window
        window.title("Mikoni Knowledge Assistant — Local Hybrid RAG")
        window.geometry("760x700")
        window.minsize(600, 500)
        window.transient(self)
        ctk.CTkLabel(window, text="Ask the local cybersecurity and networking knowledge base",
                     font=("Arial", 16, "bold")).pack(anchor="w", padx=16, pady=(16, 8))
        question = ctk.CTkEntry(window, placeholder_text="Type a question…")
        question.pack(fill="x", padx=16, pady=6)
        status = ctk.CTkLabel(window, text="Ready", anchor="w", text_color="gray")
        status.pack(fill="x", padx=16, pady=4)
        answer = ctk.CTkTextbox(window, height=150, wrap="word")
        answer.pack(fill="both", expand=True, padx=16, pady=6)
        sources = ctk.CTkTextbox(window, height=230, wrap="word")
        sources.pack(fill="both", expand=True, padx=16, pady=(6, 12))
        submit = ctk.CTkButton(window, text="Search and answer")
        submit.pack(anchor="e", padx=16, pady=(0, 12))

        def complete(result, error) -> None:
            submit.configure(state="normal")
            if error:
                status.configure(text=f"Error: {error}", text_color="#e06c75")
                return
            status.configure(text="Answered from retrieved context" if result.based_on_context
                             else "Insufficient local context; no LLM answer requested",
                             text_color="#7fc8a9" if result.based_on_context else "orange")
            answer.configure(state="normal")
            answer.delete("1.0", "end")
            answer.insert("1.0", result.answer)
            answer.configure(state="disabled")
            sources.configure(state="normal")
            sources.delete("1.0", "end")
            if result.sources:
                blocks = []
                for source in result.sources:
                    distance = source.get("distance")
                    metric = f" | cosine distance: {distance:.4f} (lower is closer)" if isinstance(distance, (int, float)) else ""
                    blocks.append(f"[{source['id']}] {source['title']}\n{source.get('path') or ''} — {source.get('section') or ''}{metric}\n{source.get('excerpt') or ''}")
                sources.insert("1.0", "\n\n".join(blocks))
            else:
                sources.insert("1.0", "No relevant sources passed the retrieval filter.")
            sources.configure(state="disabled")

        def submit_question() -> None:
            query = question.get().strip()
            if not query:
                status.configure(text="Enter a question", text_color="orange")
                return
            submit.configure(state="disabled")
            status.configure(text="Searching, embedding, and generating…", text_color="cyan")
            answer.configure(state="normal")
            answer.delete("1.0", "end")
            answer.configure(state="disabled")
            self.controller.answer_rag(query, complete)

        submit.configure(command=submit_question)
        question.bind("<Return>", lambda _event: submit_question())
        window.protocol("WM_DELETE_WINDOW", window.withdraw)
        question.focus_set()

    def on_close(self) -> None:
        self.controller.stop(update_ui=False)
        self.destroy()
