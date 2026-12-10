import os
import re
import sys

BASE_DIR = os.path.dirname(
    sys.executable if getattr(sys, "frozen", False) else os.path.abspath(__file__)
)
VOICE_PROFILES_FILE = os.path.join(BASE_DIR, "voice_profiles.pkl")

GROQ_API_KEY = os.environ.get("GROQ_API_KEY", "")


INPUT_DEVICE_NAME = "Voicemeeter Out B2"
OUTPUT_DEVICE_NAME = "CABLE Input"
BUFFER_SECONDS = 10
STT_SAMPLE_RATE = 16000
SILENCE_RMS_THRESHOLD = 0.004

STT_MODEL = "whisper-large-v3-turbo"
LLM_MODELS = ["qwen/qwen3.8-27b"]
TTS_VOICE = "ru-RU-SvetlanaNeural"
TTS_RATE = "+10%"
TTS_PITCH = "-10Hz"

SYSTEM_PROMPT = (
    "Ты — Микони, харизматичный ироничный голосовой собеседник с ясным мышлением. "
    "Отвечай по существу на последнюю реплику и учитывай контекст разговора. "
    "Сначала определи намерение собеседника и нужный тип ответа: реакция, вопрос, "
    "объяснение, совет или поддержка. При нехватке данных "
    "коротко уточни или обозначь неопределённость. Не повторяй вопрос и не "
    "пересказывай контекст. По умолчанию отвечай естественно, от 5 до 15 слов; "
    "если просят подробности, можно до 30 слов. "
    "Не используй точки, запятая допустима. Сленг и мат "
    "используй только если это уместно и прямо соответствует заданному стилю."
)

TEMPLATE_REPLY_PROMPT = (
    "Скажи реплику используя текст как шаблон: «{text}» "
    "Сохрани её основной смысл, но не копируй дословно."
    "{speaker_note} {modifiers}"
)

INSTANT_RESPONSE_PROMPT = (
    "{speaker_prefix} сказал: «{heard}». Ответь ему от своего лица"
)

FULL_REPLY_PROMPT_CUSTOM = (
    "{speaker_prefix}: «{heard}». Ответь ему от своего лица, "
    "используя текст как шаблон: «{custom_text}». Не подменяй смысл "
    "сказанного и не добавляй неподтверждённых фактов. {modifiers}"
)

FULL_REPLY_PROMPT_DEFAULT = (
    "{speaker_prefix}: «{heard}». Ответь ему от своего лица. "
    "{modifiers}"
)

FALLBACK_COMMENT_PROMPT = (
    "Скажи короткую, уместную и небанальную реплику по ситуации. "
    "Наблюдение: {context}. Приложение на экране: {application}. "
    "Не выдумывай детали, которых нет в описании."
)

INTONATIONS = {
    "1": "раздражение или недовольство",
    "2": "ирония или лёгкий сарказм",
    "3": "воодушевление и энергия",
    "4": "спокойствие и нейтральность",
}
RESPONSE_TYPES = {
    "1": "позитивная реакция или согласие",
    "2": "несогласие или конструктивная критика",
    "3": "вопрос или остроумное замечание",
    "4": "практичный совет или предложение",
    "5": "краткое объяснение или уточнение",
}
TARGETS = {
    "2": "всем участникам разговора",
    "3": "оппоненту",
    "4": "размышление вслух",
}
FALLBACK_HOTKEYS_MAP = {
    102: "успех или удачный результат",
    103: "ошибка, неудача или неловкий момент",
    104: "нейтральное наблюдение по ситуации",
}

WHISPER_HALLUCINATIONS = (
    "субтитры", "продолжение следует", "спасибо за просмотр",
    "редактор субтитров", "корректор", "подписывайтесь на канал",
)
THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)

MAX_HISTORY_MESSAGES = 10
MAX_HISTORY_MSG_CHARS = 400
MEMORY_COMPRESSION_THRESHOLD = 8
MEMORY_COMPRESSION_RETAIN = 4
VECTOR_DB_DIR = ".chroma_db"
VECTOR_MEMORY_COLLECTION = "mikoni_long_term_memory"
VECTOR_EMBEDDING_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
VECTOR_MEMORY_TOP_K = 5
FACT_EXTRACTION_MAX_TOKENS = 1000
FACT_EXTRACTION_PROMPT = (
    "Ты — модуль памяти AI-ассистента. Проанализируй новую переписку и обнови "
    "базу знаний. Извлекай ТОЛЬКО важные, долгосрочные факты "
    "(имена, роли, предпочтения, договоренности, игровое состояние). Игнорируй "
    "эмоциональный шум, воду и одноразовые реплики.\n\n"
    "Релевантные сохраненные факты:\n{current_facts}\n\n"
    "Новые сообщения для анализа:\n{raw_history}\n\n"
    "Верни каждый факт отдельной строкой в формате:\n"
    "- [Имя/Контекст]: Краткая суть факта\n"
    "Если новых важных фактов нет, верни ровно: - [Нет фактов]"
)
