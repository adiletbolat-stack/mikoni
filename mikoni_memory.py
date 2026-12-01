import hashlib
import os
import re
import threading
from datetime import datetime, timezone
from typing import Callable

from mikoni_config import (
    FACT_EXTRACTION_MAX_TOKENS,
    FACT_EXTRACTION_PROMPT,
    MAX_HISTORY_MESSAGES,
    MAX_HISTORY_MSG_CHARS,
    MEMORY_COMPRESSION_RETAIN,
    MEMORY_COMPRESSION_THRESHOLD,
    VECTOR_DB_DIR,
    VECTOR_EMBEDDING_MODEL,
    VECTOR_MEMORY_COLLECTION,
    VECTOR_MEMORY_TOP_K,
)


class MemoryStore:
    def __init__(self, base_dir: str | None = None):
        self.short_term_history: list[dict[str, str]] = []
        self.history_lock = threading.Lock()
        self.compression_lock = threading.Lock()
        self.vector_lock = threading.Lock()
        self.player_names_lock = threading.Lock()
        self._player_names: set[str] = set()
        self.vector_ready = threading.Event()
        self._vector_init_finished = threading.Event()
        self.vector_collection = None
        self.vector_client = None
        self._pending_vector_facts: list[tuple[str, dict]] = []
        self._vector_db_dir = os.path.join(
            base_dir or os.path.dirname(os.path.abspath(__file__)),
            VECTOR_DB_DIR,
        )
        threading.Thread(
            target=self._initialize_vector_store,
            daemon=True,
            name="VectorMemoryInit",
        ).start()

    def _initialize_vector_store(self) -> None:
        try:
            import chromadb
            from chromadb.utils import embedding_functions

            embedding_function = (
                embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=VECTOR_EMBEDDING_MODEL,
                    device="cpu",
                )
            )
            embedding_function(["warm up vector memory"])
            client = chromadb.PersistentClient(path=self._vector_db_dir)
            collection = client.get_or_create_collection(
                name=VECTOR_MEMORY_COLLECTION,
                embedding_function=embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
            with self.vector_lock:
                self.vector_client = client
                self.vector_collection = collection
                pending, self._pending_vector_facts = (
                    self._pending_vector_facts,
                    [],
                )
                self.vector_ready.set()
            for text, metadata in pending:
                self._write_vector_fact(text, metadata)
            self._load_player_names()
            print(f"[Память] Векторная база готова: {self._vector_db_dir}")
        except Exception as error:
            print(f"[Память] Векторный поиск недоступен: {error}")
            with self.vector_lock:
                self._pending_vector_facts.clear()
        finally:
            self._vector_init_finished.set()

    def _load_player_names(self) -> None:
        try:
            with self.vector_lock:
                collection = self.vector_collection
                if collection is None:
                    return
                records = collection.get(include=["metadatas"])
            names = {
                metadata["speaker"]
                for metadata in records.get("metadatas", [])
                if metadata
                and metadata.get("speaker")
                and metadata.get("type") in {"player_profile", "player_fact"}
            }
            with self.player_names_lock:
                self._player_names.update(names)
        except Exception as error:
            print(f"[Память] Не удалось загрузить список профилей: {error}")

    @staticmethod
    def _vector_fact_id(text: str, metadata: dict) -> str:
        identity = "\0".join(
            (text.strip().casefold(), str(metadata.get("speaker", "")),
             str(metadata.get("type", "")))
        )
        return hashlib.sha256(identity.encode("utf-8")).hexdigest()

    def _write_vector_fact(self, text: str, metadata: dict) -> bool:
        safe_metadata = {
            key: value if isinstance(value, (str, int, float, bool))
            else str(value)
            for key, value in metadata.items()
            if value is not None
        }
        safe_metadata.setdefault(
            "timestamp", datetime.now(timezone.utc).isoformat()
        )
        try:
            with self.vector_lock:
                collection = self.vector_collection
                if collection is None:
                    return False
                collection.upsert(
                    ids=[self._vector_fact_id(text, safe_metadata)],
                    documents=[text],
                    metadatas=[safe_metadata],
                )
            speaker = safe_metadata.get("speaker")
            if (
                isinstance(speaker, str)
                and speaker
                and safe_metadata.get("type") in {"player_profile", "player_fact"}
            ):
                with self.player_names_lock:
                    self._player_names.add(speaker)
            return True
        except Exception as error:
            print(f"[Память] Не удалось записать в векторную базу: {error}")
            return False

    def add_fact(self, text: str, metadata: dict | None = None) -> bool:
        text = text.strip()
        if not text:
            return False
        fact_metadata = dict(metadata or {})
        if not self.vector_ready.is_set():
            with self.vector_lock:
                if not self.vector_ready.is_set():
                    if self._vector_init_finished.is_set():
                        return False
                    self._pending_vector_facts.append((text, fact_metadata))
                    return True
        return self._write_vector_fact(text, fact_metadata)

    def search_relevant_context(
        self, query_text: str, top_k: int = VECTOR_MEMORY_TOP_K
    ) -> list[str]:
        query_text = query_text.strip()
        if not query_text or top_k < 1 or not self.vector_ready.is_set():
            return []
        try:
            with self.vector_lock:
                collection = self.vector_collection
                if collection is None:
                    return []
                results = collection.query(
                    query_texts=[query_text],
                    n_results=top_k,
                    include=["documents"],
                )
            documents = results.get("documents") or []
            return [
                document
                for document in (documents[0] if documents else [])
                if isinstance(document, str) and document.strip()
            ]
        except Exception as error:
            print(f"[Память] Ошибка векторного поиска: {error}")
            return []

    def remember_exchange(self, user_text: str, assistant_text: str) -> None:
        def clip(text: str) -> str:
            text = (text or "").strip()
            return (
                text if len(text) <= MAX_HISTORY_MSG_CHARS
                else text[:MAX_HISTORY_MSG_CHARS].rstrip() + "…"
            )

        user_text, assistant_text = clip(user_text), clip(assistant_text)
        if not user_text or not assistant_text:
            return
        with self.history_lock:
            self.short_term_history.extend((
                {"role": "user", "content": user_text},
                {"role": "assistant", "content": assistant_text},
            ))
            if len(self.short_term_history) > MAX_HISTORY_MESSAGES:
                del self.short_term_history[:-MAX_HISTORY_MESSAGES]
                while (
                    self.short_term_history
                    and self.short_term_history[0]["role"] != "user"
                ):
                    self.short_term_history.pop(0)

    def snapshot_history(self) -> list[dict[str, str]]:
        with self.history_lock:
            return [dict(message) for message in self.short_term_history]

    def format_for_prompt(self, current_query: str | None = None) -> str:
        if current_query:
            relevant_facts = self.search_relevant_context(current_query)
            if not relevant_facts:
                return ""
            return (
                "\n\n[Найденный релевантный контекст из долгосрочной памяти]:\n"
                + "\n".join(f"- {fact}" for fact in relevant_facts)
            )
        return ""

    def player_names(self) -> list[str]:
        with self.player_names_lock:
            return sorted(self._player_names)

    def ensure_player(self, name: str) -> None:
        name = name.strip()
        if not name:
            return
        if self.add_fact(
            f"Профиль собеседника: {name}",
            {"speaker": name, "type": "player_profile"},
        ):
            print(f"[Память] Профиль «{name}» сохранён в векторной базе.")

    @staticmethod
    def _parse_extracted_facts(text: str) -> list[tuple[str, dict]] | None:
        facts: list[tuple[str, dict]] = []
        for line in text.splitlines():
            match = re.match(r"^\s*[-*]\s*\[([^\]]+)\]\s*:\s*(.+?)\s*$", line)
            if match is None:
                continue
            subject, fact = match.groups()
            subject, fact = subject.strip(), fact.strip()
            if not subject or not fact:
                continue
            if subject.casefold() in {"нет фактов", "нет значимых фактов"}:
                continue
            if subject.casefold() in {"контекст", "общий контекст"}:
                facts.append((fact, {"type": "session_fact"}))
            else:
                facts.append((
                    f"{subject}: {fact}",
                    {"speaker": subject, "type": "player_fact"},
                ))
        if facts:
            return facts
        if "- [нет фактов]" in text.casefold():
            return []
        return None

    def _compress_memory(self, llm_chat: Callable, force: bool) -> None:
        compressed_successfully = False
        try:
            if not self.vector_ready.is_set():
                print(
                    "[Память] Сжатие отложено: векторная база недоступна."
                )
                return
            with self.history_lock:
                history = [dict(message) for message in self.short_term_history]
                if not history:
                    print("[Память] Нет короткой истории для сжатия.")
                    return
                if not force and len(history) < MEMORY_COMPRESSION_THRESHOLD:
                    return
                if force:
                    batch = history
                else:
                    batch_size = max(
                        2, len(history) - MEMORY_COMPRESSION_RETAIN
                    )
                    batch = history[:batch_size]
                batch_entries = self.short_term_history[:len(batch)]

            raw_history = "\n".join(
                ("Собеседник/контекст" if item["role"] == "user" else "Микони")
                + f": {item['content']}"
                for item in batch
            )
            prompt = FACT_EXTRACTION_PROMPT.format(
                current_facts="\n".join(
                    f"- {fact}"
                    for fact in self.search_relevant_context(raw_history, top_k=5)
                ) or "- Нет подходящих фактов",
                raw_history=raw_history,
            )
            messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": "Обнови базу знаний по инструкции."},
            ]
            raw = llm_chat(
                messages,
                temperature=0.2,
                max_tokens=FACT_EXTRACTION_MAX_TOKENS,
            )
            if not raw:
                print("[Память] Модель не вернула факты.")
                return
            extracted = self._parse_extracted_facts(raw)
            if extracted is None:
                print("[Память] Не удалось разобрать список фактов модели.")
                return

            for fact, metadata in extracted:
                if not self.add_fact(fact, metadata):
                    print(
                        "[Память] Не удалось сохранить факт; "
                        "история оставлена для повторной обработки."
                    )
                    return
            compressed_successfully = True
            with self.history_lock:
                current_prefix = self.short_term_history[:len(batch_entries)]
                if all(
                    current is processed
                    for current, processed in zip(current_prefix, batch_entries)
                ) and len(current_prefix) == len(batch_entries):
                    del self.short_term_history[:len(batch)]
                else:
                    print(
                        "[Память] История изменилась во время сжатия; "
                        "обработанные реплики оставлены."
                    )
            print(
                f"[Память] Добавлено фактов: {len(extracted)}, "
                "обработанные реплики сжаты."
            )
        except Exception as error:
            print(f"[Память] Ошибка фонового сжатия: {error}")
        finally:
            self.compression_lock.release()
            if compressed_successfully:
                self.trigger_compression_if_needed(llm_chat)

    def compress_memory_async(
        self,
        chat_completion_func: Callable,
        force: bool = False,
    ) -> bool:
        with self.history_lock:
            history_size = len(self.short_term_history)
        if not force and history_size < MEMORY_COMPRESSION_THRESHOLD:
            return False
        if not self.compression_lock.acquire(blocking=False):
            return False
        worker = threading.Thread(
            target=self._compress_memory,
            args=(chat_completion_func, force),
            daemon=True,
            name="MemoryCompressor",
        )
        try:
            worker.start()
        except Exception:
            self.compression_lock.release()
            raise
        return True

    def trigger_compression_if_needed(self, chat_completion_func: Callable) -> bool:
        return self.compress_memory_async(chat_completion_func)

    def start_update(self, llm_chat: Callable) -> None:
        self.compress_memory_async(llm_chat, force=True)
