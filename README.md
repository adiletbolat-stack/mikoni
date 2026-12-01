# Mikoni

## Local Hybrid RAG knowledge assistant

Mikoni includes an optional text question panel for a local cybersecurity and networking knowledge base. It uses the existing Obsidian Markdown parser, SQLite/FTS5 catalog, Sentence Transformers embeddings, Chroma vector store, and hybrid retrieval engine. Retrieved excerpts are sent to Groq for answer generation and shown with source paths and excerpts. This is isolated from the voice-memory database and its vector collection.

### Prepare the demo index

Use Python 3.10+ with the dependencies in `requirements.txt`. In PowerShell, from the repository root:

```powershell
$env:GROQ_API_KEY = "your Groq API key"
powershell -NoProfile -ExecutionPolicy Bypass -File .\tools\build_rag_demo_dataset.ps1
python .\mikoni_rag_demo.py --check
python .\mikoni_rag_demo.py --index
python .\mikoni_rag_demo.py --calibrate
python .\mikoni_rag_eval.py --k 5
python .\mikoni.py
```

The data set has 30 structured Markdown notes under `data/rag_demo/vault`. The SQLite catalog and Chroma collection default to a separate `rag_demo` directory beside Mikoni's configured data directory. Override the paths with absolute `MIKONI_RAG_DEMO_VAULT` and `MIKONI_RAG_DEMO_DATA` values when needed. The indexing command intentionally writes only to the demo directory; it does not migrate or clear production data. The first embedding run downloads/loads the configured model and can take time.

Open **Open Knowledge Assistant** in the main window to ask questions. Search and generation run in a worker thread. The panel displays the answer, retrieval state, citations, source paths, excerpts, and cosine distances when present. If retrieval has no context, Mikoni skips the LLM call and reports that the local collection is insufficient. `GROQ_API_KEY` is required only for answer generation; indexing and retrieval are local.

Project architecture, limitations, evaluation, and a short demo script are in [docs/RAG_PROJECT.md](docs/RAG_PROJECT.md), [docs/RAG_ARCHITECTURE.md](docs/RAG_ARCHITECTURE.md), and [docs/RAG_VIDEO_SCRIPT.md](docs/RAG_VIDEO_SCRIPT.md).

Mikoni — голосовой AI-ассистент для Windows. Приложение захватывает звук из выбранного аудиоустройства, распознаёт речь, формирует ответ с помощью Groq и озвучивает его через Edge TTS. Для поиска долгосрочных воспоминаний используется локальная векторная база ChromaDB.

## Возможности

- Захват аудио в циклический буфер и распознавание русской речи.
- Ответ на реплику, генерация ответа по идее и прямая озвучка текста.
- Быстрые контекстные реплики и моментальный ответ без окна ввода.
- Распознавание голосовых профилей собеседников.
- Краткая оперативная история и фоновое извлечение фактов в ChromaDB.
- Окно живых логов с выводом `print`-сообщений и отправляемых LLM-промптов.

## Требования

- Windows 10/11.
- Python 3.10 или новее; разработка и проверка проекта выполнялись на Python 3.12.
- Рабочие аудиоустройства, указанные в конфигурации проекта.
- Ключ API Groq с доступом к настроенным моделям.
- Интернет для обращения к Groq и Edge TTS. Векторные эмбеддинги рассчитываются локально.

## Установка и запуск

Откройте PowerShell в папке проекта и выполните:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Перед первым запуском настройте API-ключ через переменную среды и аудиоустройства в [mikoni_config.py](./mikoni_config.py):

- `GROQ_API_KEY` — ключ API Groq. Задайте его в переменной среды Windows; ключ не хранится в исходном коде.
- `INPUT_DEVICE_NAME` — часть названия устройства, из которого захватывается звук. По умолчанию `Voicemeeter Out B2`.
- `OUTPUT_DEVICE_NAME` — часть названия устройства для озвучивания. По умолчанию `CABLE Input`.

Затем запустите приложение:

```powershell
python mikoni.py
```

В открывшемся окне нажмите **«Запустить Микони»**. Если заданные устройства недоступны, выберите подходящие имена в конфигурации и перезапустите приложение.

При первом старте векторной памяти ChromaDB библиотека `sentence-transformers` может загрузить модель `paraphrase-multilingual-MiniLM-L12-v2`. Загрузка и прогрев выполняются в фоновом потоке; для первого запуска нужно интернет-соединение и место на диске.

## Горячие клавиши

Горячие клавиши работают после запуска Mikoni:

| Комбинация | Действие |
| --- | --- |
| `Alt+R` | Захват последней реплики, окно настройки ответа и генерация ответа |
| `Alt+Y` | Окно ввода идеи и генерация реплики по шаблону |
| `Alt+T` | Окно ввода текста для прямой озвучки |
| `Alt+\` | Моментальный ответ по аудиобуферу без окна ввода |
| `Alt+M` | Запустить фоновое обновление памяти |
| `Alt+1` | Быстрая реплика об успехе |
| `Alt+2` | Быстрая реплика об ошибке или неудаче |
| `Alt+3` | Нейтральная реплика по ситуации |

У комбинаций `Alt+R` и `Alt+Y` окно можно подтвердить клавишей `\`; `Esc` отменяет ввод.

Кнопка **«Открыть логи»** в основном окне показывает текущие логи, в том числе промпты, отправляемые модели.

## Память

- Короткая история хранится только в оперативной памяти и ограничена настройками `MAX_HISTORY_MESSAGES` и `MAX_HISTORY_MSG_CHARS`.
- Когда история достигает `MEMORY_COMPRESSION_THRESHOLD`, фоновая задача просит LLM извлечь важные факты. После успешной обработки старые реплики удаляются из короткой истории.
- Долгосрочные факты и эпизоды сохраняются в локальной персистентной базе `.chroma_db` в папке проекта. Подходящие факты выбираются семантическим поиском и добавляются в промпт.
- Список имён, используемый при выборе собеседника, берётся из метаданных ChromaDB.
- Файл `memory.json` больше не используется. Если нужна информация из старой копии, импортируйте её в ChromaDB отдельной процедурой до удаления этой копии; приложение автоматически JSON не загружает.

Не удаляйте `.chroma_db`, если хотите сохранить долговременную память. Резервное копирование базы выполняйте при закрытом приложении.

## Конфигурация промптов и моделей

Основные системные и пользовательские шаблоны находятся в `mikoni_config.py`. Там же задаются:

- модели Groq для распознавания и генерации (`STT_MODEL`, `LLM_MODELS`);
- параметры речи Edge TTS (`TTS_VOICE`, `TTS_RATE`, `TTS_PITCH`);
- название локальной embedding-модели и размер выборки из памяти (`VECTOR_EMBEDDING_MODEL`, `VECTOR_MEMORY_TOP_K`);
- настройки лимитов истории и фонового сжатия.

Изменение имён или настроек модели эмбеддингов может потребовать повторной загрузки модели; база находится в `.chroma_db`.

## Основные файлы

| Файл | Назначение |
| --- | --- |
| `mikoni.py` | Создание приложения, обработка режимов и взаимодействие сервисов |
| `mikoni_ui.py` | Панель управления, окна ввода, глобальные горячие клавиши и окно логов |
| `mikoni_audio.py` | Захват и подготовка аудио |
| `mikoni_services.py` | Groq, распознавание речи, голосовые профили и озвучивание |
| `mikoni_memory.py` | Оперативная история, извлечение фактов и векторный поиск ChromaDB |
| `mikoni_config.py` | API-ключ, устройства и настройки моделей/промптов |
| `requirements.txt` | Python-зависимости |
| `.chroma_db/` | Локальная долгосрочная векторная память, создаётся при запуске |
| `voice_profiles.pkl` | Файл голосовых профилей, создаётся при их сохранении |

## Приватность

Для распознавания и ответа аудиоданные и текст реплики отправляются в Groq. Голосовой ответ синтезируется через Edge TTS. Embeddings и поиск по долговременной памяти выполняются локально; сами промпты и контекст отправляются Groq для генерации ответа. Окно логов показывает промпты и текстовые события, поэтому не оставляйте его открытым при демонстрации, если в диалоге есть приватная информация.
