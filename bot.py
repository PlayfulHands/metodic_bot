"""Методический помощник ДОО: VK Bots Long Poll + GigaChat + локальная база знаний."""

import json
import logging
import os
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import requests
import vk_api
from gigachat import GigaChat
from pydantic_settings import BaseSettings, SettingsConfigDict
from vk_api.bot_longpoll import VkBotEventType, VkBotLongPoll
from vk_api.keyboard import VkKeyboard, VkKeyboardColor
from vk_api.utils import get_random_id

from knowledge import KnowledgeBase, SUPPORTED_EXTS, URL_SIDECAR_SUFFIX

# ============================= НАСТРОЙКИ =============================


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    vk_token: str
    vk_group_id: int
    giga_credentials: str
    giga_model: str = "GigaChat-2"
    giga_verify_ssl: bool = False

    cooldown_seconds: int = 5
    max_history: int = 6
    log_file: str = "logs/bot.log"

    knowledge_folder: str = "knowledge"
    knowledge_enabled: bool = True
    knowledge_top_k: int = 4
    knowledge_max_chars: int = 4000
    knowledge_chunk_size: int = 900

    admin_ids: str = ""

    @property
    def admin_id_list(self) -> list[int]:
        return [
            int(x.strip()) for x in self.admin_ids.split(",")
            if x.strip().isdigit()
        ]


settings = Settings()


def setup_logging() -> None:
    log_dir = os.path.dirname(settings.log_file) or "."
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        filename=settings.log_file,
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        encoding="utf-8",
    )


# ============================= ТЕКСТОВЫЕ УТИЛИТЫ =============================


def clean_text(text: str) -> str:
    if not text:
        return text
    text = text.replace("**", "").replace("__", "")
    text = re.sub(r"^#{1,6}\s*", "", text, flags=re.MULTILINE)
    text = text.replace("```", "").replace("`", "")
    text = re.sub(r"^\s*[\-\*]\s+", "• ", text, flags=re.MULTILINE)
    text = text.replace("---", "──────────")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_text(text: str, limit: int = 3800) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts: list[str] = []
    current = ""
    for para in text.split("\n\n"):
        if len(para) > limit:
            if current:
                parts.append(current.strip())
                current = ""
            words = para.split(" ")
            chunk = ""
            for w in words:
                if len(chunk) + len(w) + 1 > limit:
                    parts.append(chunk.strip())
                    chunk = w
                else:
                    chunk += (" " if chunk else "") + w
            if chunk:
                parts.append(chunk.strip())
            continue
        if len(current) + len(para) + 2 > limit:
            if current:
                parts.append(current.strip())
            current = para
        else:
            current += ("\n\n" if current else "") + para
    if current:
        parts.append(current.strip())
    return parts


def safe_filename(name: str, max_len: int = 100) -> str:
    name = re.sub(r"[^\w\s\-\.]", "_", name).strip()
    name = re.sub(r"\s+", " ", name)
    if len(name) > max_len:
        base, ext = name.rsplit(".", 1) if "." in name else (name, "")
        name = base[: max_len - len(ext) - 1] + ("." + ext if ext else "")
    return name or "file"


# ============================= VK-КЛИЕНТ =============================

log = logging.getLogger(__name__)


class VKClient:
    def __init__(self, token: str, group_id: int):
        self.group_id = group_id
        self.session = vk_api.VkApi(token=token)
        self.api = self.session.get_api()
        self.longpoll = VkBotLongPoll(self.session, group_id=group_id)

    def send(self, user_id: int, text: str, keyboard: Optional[str] = None) -> None:
        try:
            parts = split_text(text)
            for i, part in enumerate(parts):
                kb = keyboard if i == len(parts) - 1 else None
                self.api.messages.send(
                    user_id=user_id,
                    message=part,
                    random_id=get_random_id(),
                    keyboard=kb,
                )
                if i < len(parts) - 1:
                    time.sleep(0.35)
        except Exception as e:
            log.error("VK send error user=%s: %s", user_id, e)

    def typing(self, user_id: int) -> None:
        try:
            self.api.messages.setActivity(
                type="typing", peer_id=user_id, group_id=self.group_id
            )
        except Exception:
            pass

    def listen(self):
        return self.longpoll.listen()

    def download_file(self, url: str, dest: Path) -> bool:
        try:
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(r.content)
            return True
        except Exception as e:
            log.error("Download failed %s: %s", url, e)
            return False


# ============================= ПАМЯТЬ =============================


class UserStorage:
    def __init__(self, max_history: int = 6, cooldown_seconds: int = 5):
        self.max_history = max_history
        self.cooldown_seconds = cooldown_seconds
        self._history: dict[int, list[dict[str, str]]] = {}
        self._states: dict[int, dict[str, Any]] = {}
        self._last_request: dict[int, dict[str, Any]] = {}
        self._last_time: dict[int, float] = {}
        self._busy: set[int] = set()
        self._last_text: dict[int, str] = {}
        self._lock = threading.Lock()

    def get_history(self, user_id: int) -> list[dict[str, str]]:
        with self._lock:
            return list(self._history.get(user_id, []))

    def append_history(self, user_id: int, role: str, content: str) -> None:
        with self._lock:
            hist = self._history.setdefault(user_id, [])
            hist.append({"role": role, "content": content})
            if len(hist) > self.max_history:
                self._history[user_id] = hist[-self.max_history:]

    def get_state(self, user_id: int) -> dict[str, Any] | None:
        with self._lock:
            return self._states.get(user_id)

    def set_state(self, user_id: int, state: dict[str, Any]) -> None:
        with self._lock:
            self._states[user_id] = state

    def clear_state(self, user_id: int) -> None:
        with self._lock:
            self._states.pop(user_id, None)

    def set_last_request(self, user_id: int, data: dict[str, Any]) -> None:
        with self._lock:
            self._last_request[user_id] = data

    def get_last_request(self, user_id: int) -> dict[str, Any] | None:
        with self._lock:
            return self._last_request.get(user_id)

    def is_busy(self, user_id: int) -> bool:
        with self._lock:
            return user_id in self._busy

    def set_busy(self, user_id: int, busy: bool = True) -> None:
        with self._lock:
            if busy:
                self._busy.add(user_id)
            else:
                self._busy.discard(user_id)

    def is_duplicate(self, user_id: int, text: str) -> bool:
        with self._lock:
            return self._last_text.get(user_id) == text.strip().lower()

    def remember_text(self, user_id: int, text: str) -> None:
        with self._lock:
            self._last_text[user_id] = text.strip().lower()

    def check_cooldown(self, user_id: int) -> tuple[bool, int]:
        now = time.time()
        with self._lock:
            prev = self._last_time.get(user_id, 0.0)
        elapsed = now - prev
        if elapsed < self.cooldown_seconds:
            return False, int(self.cooldown_seconds - elapsed) + 1
        return True, 0

    def start_cooldown(self, user_id: int) -> None:
        with self._lock:
            self._last_time[user_id] = time.time()


# ============================= AI-КЛИЕНТ =============================

SYSTEM_SUFFIX = (
    " Пиши простым текстом без Markdown. "
    "Для заголовков используй эмодзи и переносы строк."
)

MATERIAL_NOTE = (
    "\n\nНиже — выдержки из методических материалов. "
    "Опирайся на них в первую очередь. "
    "В тексте ответа обязательно ссылайся на источник по имени файла: "
    "например, «Согласно документу [ФГОС ДОО.pdf]...». "
    "Не выдумывай источники, указывай только те, что перечислены ниже."
)


class AIClient:
    def __init__(
        self,
        credentials: str,
        model: str,
        verify_ssl: bool,
        storage: UserStorage,
        knowledge: KnowledgeBase | None = None,
    ):
        self.giga = GigaChat(
            credentials=credentials,
            model=model,
            verify_ssl_certs=verify_ssl,
        )
        self.storage = storage
        self.knowledge = knowledge

    def _pick_query(self, user_prompt: str, history: list[dict[str, str]]) -> str:
        if len(user_prompt) >= 30:
            return user_prompt
        for msg in reversed(history):
            if msg["role"] == "user" and len(msg["content"]) >= 20:
                return msg["content"]
        return user_prompt

    def ask(
        self,
        user_id: int,
        system_prompt: str,
        user_prompt: str,
        use_history: bool = True,
    ) -> tuple[str, bool, list[dict]]:
        history = self.storage.get_history(user_id) if use_history else []

        full_system = system_prompt + SYSTEM_SUFFIX
        used_kb = False
        sources: list[dict] = []

        if self.knowledge:
            query = self._pick_query(user_prompt, history)
            context, sources = self.knowledge.build_context(query)
            if context:
                full_system += MATERIAL_NOTE + "\n\n" + context
                used_kb = True
                log.info(
                    "Knowledge used user=%s, %s chars, %s sources",
                    user_id, len(context), len(sources),
                )

        messages = [{"role": "system", "content": full_system}]
        messages.extend(history)
        messages.append({"role": "user", "content": user_prompt})

        for attempt in range(2):
            try:
                response = self.giga.chat({"messages": messages})
                answer = clean_text(response.choices[0].message.content)
                if use_history:
                    self.storage.append_history(user_id, "user", user_prompt)
                    self.storage.append_history(user_id, "assistant", answer)
                return answer, used_kb, sources
            except Exception as e:
                log.error("GigaChat attempt %s user=%s: %s", attempt + 1, user_id, e)
                if attempt == 0:
                    time.sleep(2)
        return "😔 Нейросеть временно недоступна. Попробуйте чуть позже.", used_kb, sources


# ============================= КЛАВИАТУРЫ =============================


def kb_main() -> str:
    """Нижняя клавиатура: только одна кнопка «Меню»."""
    kb = VkKeyboard(one_time=False)
    kb.add_button("📋 Меню", color=VkKeyboardColor.PRIMARY, payload={"cmd": "open_menu"})
    return kb.get_keyboard()


def kb_menu() -> str:
    """Главное inline-меню."""
    kb = VkKeyboard(inline=True)
    kb.add_button("🧩 Образовательные области", color=VkKeyboardColor.PRIMARY, payload={"cmd": "menu_edu"})
    kb.add_button("📝 Конспекты", color=VkKeyboardColor.PRIMARY, payload={"cmd": "menu_notes"})
    kb.add_line()
    kb.add_button("📅 Планирование", color=VkKeyboardColor.SECONDARY, payload={"cmd": "menu_plan"})
    kb.add_button("⚖️ ФГОС", color=VkKeyboardColor.SECONDARY, payload={"cmd": "menu_fgos"})
    kb.add_line()
    kb.add_button("❓ Помощь", color=VkKeyboardColor.POSITIVE, payload={"cmd": "help"})
    return kb.get_keyboard()


def kb_back() -> str:
    kb = VkKeyboard(inline=True)
    kb.add_button("⬅️ В главное меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


def kb_after_answer() -> str:
    kb = VkKeyboard(inline=True)
    kb.add_button("🔄 Ещё вариант", color=VkKeyboardColor.PRIMARY, payload={"cmd": "regen"})
    kb.add_button("✂️ Короче", color=VkKeyboardColor.SECONDARY, payload={"cmd": "shorten"})
    kb.add_button("➕ Подробнее", color=VkKeyboardColor.SECONDARY, payload={"cmd": "expand"})
    kb.add_line()
    kb.add_button("👍", color=VkKeyboardColor.POSITIVE, payload={"cmd": "like"})
    kb.add_button("👎", color=VkKeyboardColor.NEGATIVE, payload={"cmd": "dislike"})
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


def kb_notes() -> str:
    kb = VkKeyboard(inline=True)
    kb.add_button("🎨 Рисование", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "note", "topic": "конспект занятия по рисованию", "age": "средняя группа"})
    kb.add_button("🧱 Лепка", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "note", "topic": "конспект занятия по лепке", "age": "старшая группа"})
    kb.add_line()
    kb.add_button("🗣 Развитие речи", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "note", "topic": "конспект занятия по развитию речи", "age": "подготовительная группа"})
    kb.add_button("🔢 Математика", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "note", "topic": "конспект занятия по ФЭМП", "age": "средняя группа"})
    kb.add_line()
    kb.add_button("✏️ Своя тема", color=VkKeyboardColor.SECONDARY,
                  payload={"cmd": "custom_topic", "type": "note"})
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


def kb_plan() -> str:
    kb = VkKeyboard(inline=True)
    kb.add_button("Тематическая неделя", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "plan", "topic": "тематическая неделя", "age": "дошкольники"})
    kb.add_button("План прогулки", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "plan", "topic": "план прогулки", "age": "дошкольники"})
    kb.add_line()
    kb.add_button("✏️ Своя тема", color=VkKeyboardColor.SECONDARY,
                  payload={"cmd": "custom_topic", "type": "plan"})
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


def kb_fgos() -> str:
    kb = VkKeyboard(inline=True)
    kb.add_button("Развивающая среда", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "fgos", "topic": "требования ФГОС к развивающей среде", "age": ""})
    kb.add_button("НОД по ФГОС", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "fgos", "topic": "организация НОД по ФГОС", "age": ""})
    kb.add_line()
    kb.add_button("✏️ Свой вопрос", color=VkKeyboardColor.SECONDARY,
                  payload={"cmd": "custom_topic", "type": "fgos"})
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


# --- Образовательные области ---

EDU_AREAS = [
    "познавательное развитие",
    "речевое развитие",
    "художественно-эстетическое развитие",
    "социально-коммуникативное развитие",
    "физическое развитие",
]


def kb_edu_areas() -> str:
    """Выбор образовательной области."""
    kb = VkKeyboard(inline=True)
    kb.add_button("🧠 Познавательное развитие", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_area", "area": "познавательное развитие"})
    kb.add_button("🗣 Речевое развитие", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_area", "area": "речевое развитие"})
    kb.add_line()
    kb.add_button("🎨 Художественно-эстетическое", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_area", "area": "художественно-эстетическое развитие"})
    kb.add_button("🤝 Социально-коммуникативное", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_area", "area": "социально-коммуникативное развитие"})
    kb.add_line()
    kb.add_button("🏃 Физическое развитие", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_area", "area": "физическое развитие"})
    kb.add_line()
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


def kb_edu_age(area: str) -> str:
    """Выбор возрастной группы для выбранной образовательной области."""
    kb = VkKeyboard(inline=True)
    kb.add_button("Младшая группа", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_age", "area": area, "age": "младшая группа"})
    kb.add_button("Средняя группа", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_age", "area": area, "age": "средняя группа"})
    kb.add_line()
    kb.add_button("Старшая группа", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_age", "area": area, "age": "старшая группа"})
    kb.add_button("Подготовительная группа", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_age", "area": area, "age": "подготовительная группа"})
    kb.add_line()
    kb.add_button("⬅️ К выбору области", color=VkKeyboardColor.SECONDARY, payload={"cmd": "menu_edu"})
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


def kb_edu_type(area: str, age: str) -> str:
    """Выбор типа материала для выбранной области и группы."""
    kb = VkKeyboard(inline=True)
    kb.add_button("📝 Конспекты НОД", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "edu_note", "area": area, "age": age,
                           "topic": f"конспект НОД по {area}"})
    kb.add_button("🎲 Картотека игр", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "edu_games", "area": area, "age": age})
    kb.add_line()
    kb.add_button("🚶 Прогулки и наблюдения", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "edu_walk", "area": area, "age": age,
                           "topic": f"прогулки и наблюдения по {area}"})
    kb.add_button("🏫 РППС", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "edu_rpps", "area": area, "age": age,
                           "topic": f"РППС по {area}"})
    kb.add_line()
    kb.add_button("👨‍👩‍👧 Работа с родителями", color=VkKeyboardColor.SECONDARY,
                  payload={"cmd": "gen", "type": "edu_parents", "area": area, "age": age,
                           "topic": f"работа с родителями по {area}"})
    kb.add_line()
    kb.add_button("⬅️ К выбору группы", color=VkKeyboardColor.SECONDARY,
                  payload={"cmd": "edu_area", "area": area})
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


def kb_edu_games(area: str, age: str) -> str:
    """Подвиды картотеки игр для выбранной области."""
    kb = VkKeyboard(inline=True)
    kb.add_button("🧩 Дидактические", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "edu_games_didactic", "area": area, "age": age,
                           "topic": f"дидактические игры по {area}"})
    if "познавательное" in area.lower():
        mobile_label = "🏃 Подвижные с познавательным элементом"
    else:
        mobile_label = "🏃 Подвижные"
    kb.add_button(mobile_label, color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "edu_games_mobile", "area": area, "age": age,
                           "topic": f"подвижные игры по {area}"})
    kb.add_line()
    kb.add_button("🗺 Игры-путешествия и квесты", color=VkKeyboardColor.PRIMARY,
                  payload={"cmd": "gen", "type": "edu_games_quest", "area": area, "age": age,
                           "topic": f"игры-путешествия и квесты по {area}"})
    kb.add_line()
    kb.add_button("⬅️ Назад", color=VkKeyboardColor.SECONDARY,
                  payload={"cmd": "edu_age", "area": area, "age": age})
    kb.add_button("⬅️ В меню", color=VkKeyboardColor.SECONDARY, payload={"cmd": "main"})
    return kb.get_keyboard()


# ============================= ТЕКСТЫ =============================

WELCOME = (
    "👋 Здравствуйте! Я — ваш цифровой помощник воспитателя.\n"
    "──────────\n"
    "📚 Отвечаю с опорой на загруженные методические материалы и указываю источники.\n\n"
    "⚠️ Мои ответы — черновики. Проверяйте перед использованием."
)

MENU_PROMPT = "📋 Выберите раздел:"

HELP = (
    "❓ Как со мной работать:\n"
    "• Нажмите «📋 Меню» внизу и выберите раздел\n"
    "• «🧩 Образовательные области» → выберите область → группу → тип материала\n"
    "• «📝 Конспекты» → готовые шаблоны конспектов\n"
    "• «📅 Планирование» → тематические недели, прогулки\n"
    "• «⚖️ ФГОС» → вопросы по стандарту\n\n"
    "После ответа доступны кнопки: ещё вариант, короче, подробнее, 👍/👎.\n\n"
    "📚 База знаний: бот ищет ответ в методических материалах и в конце указывает ссылки."
)

ADMIN_HELP = (
    "🛠 Команды администратора:\n"
    "• Отправьте файл (.txt, .md, .docx, .pdf, .csv) — он попадёт в базу знаний, и бот сохранит ссылку на него.\n"
    "• /kb_stats — статистика базы знаний.\n"
    "• /kb_reload — перезагрузить базу знаний.\n"
    "• /kb_list — список загруженных файлов.\n"
    "• /kb_links — показать ссылки на все файлы.\n"
    "• /myid — показать ваш VK user_id (для заполнения ADMIN_IDS)."
)

PROMPTS: dict[str, tuple[str, str]] = {
    "game": (
        "Ты — опытный методист дошкольного образования.",
        "Придумай подробное описание игры: {topic}.{age}{area} "
        "Укажи цель, возраст, материалы, ход игры и роль воспитателя.",
    ),
    "note": (
        "Ты — опытный методист дошкольного образования. В конце напомни, что это черновик.",
        "Составь подробный черновик конспекта занятия: {topic}.{age}{area} "
        "Структура: тема, возраст, цель, задачи, материалы, ход занятия, вопросы детям.",
    ),
    "plan": (
        "Ты — опытный методист дошкольного образования.",
        "Составь подробный план: {topic}.{age}{area} "
        "Разбей по дням или этапам, добавь цели и материалы.",
    ),
    "parents": (
        "Ты — вежливый и опытный воспитатель детского сада.",
        "Напиши доброжелательный текст для родителей: {topic}.{age}{area}",
    ),
    "fgos": (
        "Ты — эксперт по дошкольному образованию и ФГОС.",
        "Объясни простым языком: {topic}.{age}{area} Приведи практические примеры.",
    ),
    # --- Образовательные области ---
    "edu_note": (
        "Ты — опытный методист дошкольного образования. В конце напомни, что это черновик.",
        "Составь подробный черновик конспекта НОД по образовательной области «{area}» "
        "для {age}. Тема: {topic}.{age}{area} "
        "Структура: тема, возраст, цель, задачи, материалы, ход НОД, вопросы детям.",
    ),
    "edu_walk": (
        "Ты — опытный методист дошкольного образования.",
        "Составь подробный план прогулки и наблюдений по образовательной области «{area}» "
        "для {age}. Тема: {topic}.{age}{area} "
        "Укажи цель, материалы, этапы прогулки, наблюдения, подвижные игры, итог.",
    ),
    "edu_rpps": (
        "Ты — эксперт по дошкольному образованию.",
        "Опиши варианты РППС по образовательной области «{area}» для {age}. "
        "Тема: {topic}.{age}{area} "
        "Укажи центры активности, оборудование, материалы, игровые зоны.",
    ),
    "edu_parents": (
        "Ты — вежливый и опытный воспитатель детского сада.",
        "Подготовь материалы для работы с родителями по образовательной области «{area}» "
        "для {age}. Тема: {topic}.{age}{area} "
        "Включи рекомендации, игры дома, памятку, вопросы для беседы.",
    ),
    "edu_games_didactic": (
        "Ты — опытный методист дошкольного образования.",
        "Составь картотеку дидактических игр по образовательной области «{area}» "
        "для {age}. Тема: {topic}.{age}{area} "
        "Для каждой игры: название, цель, материалы, ход, варианты усложнения. Дай 5–7 игр.",
    ),
    "edu_games_mobile": (
        "Ты — опытный методист дошкольного образования.",
        "Составь картотеку подвижных игр по образовательной области «{area}» "
        "для {age}. Тема: {topic}.{age}{area} "
        "Для каждой игры: название, цель, ход, правила, познавательный/развивающий элемент. Дай 4–6 игр.",
    ),
    "edu_games_quest": (
        "Ты — опытный методист дошкольного образования.",
        "Составь картотеку игр-путешествий и квестов по образовательной области «{area}» "
        "для {age}. Тема: {topic}.{age}{area} "
        "Для каждого квеста: название, цель, маршрут, задания, материалы. Дай 3–5 сценариев.",
    ),
}

TOPIC_HINTS = {
    "game": "напишите тему игры, например: «осенняя прогулка для средней группы»",
    "note": "напишите тему занятия, например: «аппликация из листьев»",
    "plan": "напишите, что планируем, например: «неделя космоса»",
    "parents": "напишите, что сообщить родителям",
    "fgos": "напишите вопрос по ФГОС",
}

MENUS = {
    "menu_notes": ("📝 Выберите тип занятия или свою тему:", kb_notes),
    "menu_plan": ("📅 Выберите тип плана или свою тему:", kb_plan),
    "menu_fgos": ("⚖️ Выберите тему по ФГОС или задайте вопрос:", kb_fgos),
}

DEFAULT_SYSTEM = (
    "Ты — помощник воспитателя детского сада. "
    "Отвечай по теме дошкольного образования, методике, играм и работе с родителями. "
    "Если в контексте есть методические материалы — обязательно опирайся на них."
)

START_TRIGGERS = (
    "начать", "start", "привет", "меню", "/start", "назад",
    "методический бот", "методический бот доо", "бот",
)


# ============================= ВСПОМОГАТЕЛЬНОЕ =============================


def _get_raw_object(event) -> dict:
    raw = getattr(event, "raw", None)
    if isinstance(raw, dict):
        obj = raw.get("object")
        if isinstance(obj, dict):
            return obj
    return {}


def _get_message(event) -> dict:
    obj = _get_raw_object(event)
    msg = obj.get("message")
    if isinstance(msg, dict):
        return msg
    return obj if isinstance(obj, dict) else {}


def _extract_text(event) -> str:
    text = getattr(event, "text", None)
    if isinstance(text, str) and text:
        return text.strip()
    msg = _get_message(event)
    text = msg.get("text")
    return (text or "").strip()


def _extract_user_id(event) -> int | None:
    uid = getattr(event, "user_id", None)
    if uid:
        return int(uid)
    msg = _get_message(event)
    uid = msg.get("from_id") or msg.get("peer_id")
    if uid:
        return int(uid)
    return None


def _extract_payload(event) -> dict[str, Any]:
    payload = getattr(event, "payload", None)
    if not payload:
        msg = _get_message(event)
        payload = msg.get("payload")
    if not payload:
        obj = _get_raw_object(event)
        payload = obj.get("payload")
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except Exception:
            payload = {}
    if isinstance(payload, list) and payload:
        payload = payload[0]
    return payload if isinstance(payload, dict) else {}


def _extract_docs(event) -> list[dict]:
    candidates = []

    att = getattr(event, "attachments", None)
    if att:
        candidates.append(att)

    msg = _get_message(event)
    if msg.get("attachments"):
        candidates.append(msg["attachments"])

    obj = _get_raw_object(event)
    if obj.get("attachments"):
        candidates.append(obj["attachments"])

    docs: list[dict] = []
    seen = set()
    for raw_att in candidates:
        if not raw_att:
            continue
        items = raw_att if isinstance(raw_att, list) else list(raw_att.values())
        for item in items:
            if not isinstance(item, dict):
                continue
            doc = item.get("doc") if isinstance(item.get("doc"), dict) else None
            if not isinstance(doc, dict) and "title" in item and ("id" in item or "url" in item):
                doc = item
            if not isinstance(doc, dict):
                continue
            key = (doc.get("owner_id"), doc.get("id"), doc.get("title"))
            if key in seen:
                continue
            seen.add(key)
            docs.append(doc)
    return docs


def _vk_doc_url(doc: dict) -> str:
    owner_id = doc.get("owner_id")
    doc_id = doc.get("id")
    if owner_id and doc_id:
        return f"https://vk.com/doc{owner_id}_{doc_id}"
    return doc.get("url", "") or ""


# ============================= ОБРАБОТЧИК =============================


class Handler:
    def __init__(
        self,
        client: VKClient,
        ai: AIClient,
        storage: UserStorage,
        knowledge: KnowledgeBase | None,
        admin_ids: set[int],
    ):
        self.client = client
        self.ai = ai
        self.storage = storage
        self.knowledge = knowledge
        self.admin_ids = admin_ids

    def handle(self, event) -> None:
        if event.type != VkBotEventType.MESSAGE_NEW:
            return

        user_id = _extract_user_id(event)
        if not user_id:
            return

        text = _extract_text(event)
        text_low = text.lower()
        payload = _extract_payload(event)
        cmd = payload.get("cmd")
        docs = _extract_docs(event)

        log.info(
            "INCOMING user=%s text=%r cmd=%s docs=%s",
            user_id, text[:80], cmd, [d.get("title") for d in docs],
        )

        # /myid — для любого пользователя
        if text_low == "/myid":
            self.client.send(
                user_id,
                f"🆔 Ваш VK user_id: {user_id}\n"
                f"Добавьте его в ADMIN_IDS в .env, если вы администратор.",
                kb_back(),
            )
            return

        # 1) Документы от администратора
        if docs and self._is_admin(user_id) and self.knowledge is not None:
            self._handle_admin_docs(user_id, docs)
            return

        # 2) Состояние «ждём тему»
        state = self.storage.get_state(user_id)
        if state and state.get("action") == "await_topic" and not cmd:
            self.storage.clear_state(user_id)
            self._generate_async(user_id, state["type"], text)
            return

        # 3) Админские команды (мгновенно, без ИИ)
        if self._is_admin(user_id):
            if text_low in ("/kb_stats", "/kb", "статистика базы"):
                self._admin_stats(user_id)
                return
            if text_low in ("/kb_reload", "перезагрузить базу"):
                self._admin_reload(user_id)
                return
            if text_low in ("/kb_list", "список файлов"):
                self._admin_list(user_id)
                return
            if text_low in ("/kb_links", "ссылки"):
                self._admin_links(user_id)
                return
            if text_low == "/admin":
                self.client.send(user_id, ADMIN_HELP, kb_back())
                return

        # 4) Кнопка «Меню» и возврат в меню
        if cmd in ("open_menu", "main"):
            self._show_menu(user_id, with_welcome=False)
            return

        # 5) Образовательные области
        if cmd == "menu_edu":
            self.client.send(
                user_id,
                "🧩 Образовательные области\n──────────\nВыберите область:",
                kb_edu_areas(),
            )
            return

        if cmd == "edu_area":
            area = payload.get("area", "")
            if not area:
                self.client.send(user_id, "Выберите область:", kb_edu_areas())
                return
            self.client.send(
                user_id,
                f"🧩 {area.capitalize()}\n──────────\nВыберите возрастную группу:",
                kb_edu_age(area),
            )
            return

        if cmd == "edu_age":
            area = payload.get("area", "")
            age = payload.get("age", "")
            if not area or not age:
                self.client.send(user_id, "Выберите область:", kb_edu_areas())
                return
            self.client.send(
                user_id,
                f"🧩 {area.capitalize()} — {age}\n──────────\nВыберите раздел:",
                kb_edu_type(area, age),
            )
            return

        if cmd == "edu_games":
            area = payload.get("area", "")
            age = payload.get("age", "")
            if not area or not age:
                self.client.send(user_id, "Выберите область:", kb_edu_areas())
                return
            self.client.send(
                user_id,
                f"🎲 Картотека игр — {area.capitalize()} ({age})\n──────────\nВыберите тип игр:",
                kb_edu_games(area, age),
            )
            return

        # 6) Старт / приветствие
        if text_low in START_TRIGGERS or any(t in text_low for t in ("методический бот",)) \
                or cmd == "start":
            self._show_menu(user_id, with_welcome=True)
            return

        # 7) Навигация
        if cmd == "help" or "помощь" in text_low or "help" in text_low:
            self.client.send(user_id, HELP, kb_back())
            return

        if cmd == "free_ai":
            self.client.send(
                user_id,
                "✨ Напишите ваш запрос одним сообщением — я сразу отвечу.",
                kb_back(),
            )
            return

        if cmd in MENUS:
            hint, kb_fn = MENUS[cmd]
            self.client.send(user_id, hint, kb_fn())
            return

        if cmd == "custom_topic":
            self._ask_custom_topic(user_id, payload.get("type", "note"))
            return

        if cmd in ("like", "dislike"):
            mark = "👍" if cmd == "like" else "👎"
            log.info("Feedback user=%s: %s", user_id, mark)
            self.client.send(user_id, f"Спасибо за оценку {mark}!", kb_back())
            return

        if cmd == "gen":
            self._generate_async(
                user_id,
                payload.get("type", "game"),
                payload.get("topic", ""),
                payload.get("age", ""),
                payload.get("area", ""),
            )
            return

        if cmd == "regen":
            self._regenerate_async(user_id)
            return

        if cmd == "shorten":
            self._transform_async(
                user_id,
                "Сократи текст, сохранив главное.",
                "Сделай предыдущий ответ короче и компактнее.",
            )
            return

        if cmd == "expand":
            self._transform_async(
                user_id,
                "Дополни текст деталями, добавь примеры.",
                "Сделай предыдущий ответ подробнее.",
            )
            return

        # 8) Свободный запрос
        if text:
            self._free_query_async(user_id, text)

    # --- Меню ---
    def _show_menu(self, user_id: int, with_welcome: bool = False) -> None:
        self.storage.clear_state(user_id)
        if with_welcome:
            self.client.send(user_id, WELCOME, kb_main())
            self.client.send(user_id, MENU_PROMPT, kb_menu())
        else:
            self.client.send(user_id, MENU_PROMPT, kb_menu())

    # --- Админские сценарии ---
    def _is_admin(self, user_id: int) -> bool:
        return user_id in self.admin_ids

    def _handle_admin_docs(self, user_id: int, docs: list[dict]) -> None:
        assert self.knowledge is not None
        before_chunks = len(self.knowledge.chunks)
        saved, skipped = [], []

        for doc in docs:
            title = doc.get("title") or "file.bin"
            url = doc.get("url")
            ext = Path(title).suffix.lower()

            if ext not in SUPPORTED_EXTS:
                skipped.append(f"{title} (формат {ext or '?'} не поддерживается)")
                continue
            if not url:
                skipped.append(f"{title} (нет ссылки для скачивания)")
                continue

            name = safe_filename(title)
            dest = self.knowledge.folder / name
            i = 1
            while dest.exists():
                dest = self.knowledge.folder / f"{Path(name).stem}_{i}{Path(name).suffix}"
                i += 1

            if self.client.download_file(url, dest):
                vk_link = _vk_doc_url(doc)
                if vk_link:
                    try:
                        sidecar = dest.with_name(dest.name + URL_SIDECAR_SUFFIX)
                        sidecar.write_text(vk_link, encoding="utf-8")
                    except Exception as e:
                        log.warning("Не удалось сохранить ссылку для %s: %s", dest.name, e)
                saved.append(dest.name)
            else:
                skipped.append(f"{title} (не удалось скачать)")

        if saved:
            self.knowledge.reload()
            after_chunks = len(self.knowledge.chunks)
            st = self.knowledge.stats()
            msg = (
                "✅ Файлы добавлены в базу знаний:\n"
                + "\n".join(f"• {s}" for s in saved)
                + f"\n\n📚 Всего: {st['chunks']} чанков из {st['files']} файлов."
            )
            if after_chunks == before_chunks:
                msg += (
                    "\n\n⚠️ Файл скачан, но текст не извлечён (0 новых чанков). "
                    "Возможно, PDF — скан без текстового слоя."
                )
        else:
            msg = "⚠️ Ни один файл не был добавлен."

        if skipped:
            msg += "\n\nПропущено:\n" + "\n".join(f"• {s}" for s in skipped)

        self.client.send(user_id, msg, kb_back())

    def _admin_stats(self, user_id: int) -> None:
        if self.knowledge is None:
            self.client.send(user_id, "База знаний отключена в .env.", kb_back())
            return
        st = self.knowledge.stats()
        self.client.send(
            user_id,
            f"📚 Статистика базы знаний:\n"
            f"• Папка: {st['folder']}\n"
            f"• Файлов: {st['files']}\n"
            f"• Чанков: {st['chunks']}",
            kb_back(),
        )

    def _admin_reload(self, user_id: int) -> None:
        if self.knowledge is None:
            self.client.send(user_id, "База знаний отключена в .env.", kb_back())
            return
        self.knowledge.reload()
        st = self.knowledge.stats()
        self.client.send(
            user_id,
            f"🔄 База знаний перезагружена.\n"
            f"📚 {st['chunks']} чанков из {st['files']} файлов.",
            kb_back(),
        )

    def _admin_list(self, user_id: int) -> None:
        if self.knowledge is None:
            self.client.send(user_id, "База знаний отключена в .env.", kb_back())
            return
        if not self.knowledge.files:
            self.client.send(user_id, "📂 В базе пока нет файлов.", kb_back())
            return
        lines = "\n".join(f"• {f}" for f in self.knowledge.files[:50])
        more = ""
        if len(self.knowledge.files) > 50:
            more = f"\n…и ещё {len(self.knowledge.files) - 50}"
        self.client.send(user_id, f"📂 Файлы в базе:\n{lines}{more}", kb_back())

    def _admin_links(self, user_id: int) -> None:
        if self.knowledge is None:
            self.client.send(user_id, "База знаний отключена в .env.", kb_back())
            return
        if not self.knowledge.files:
            self.client.send(user_id, "📂 В базе пока нет файлов.", kb_back())
            return
        lines = []
        for f in self.knowledge.files[:50]:
            url = self.knowledge._source_urls.get(f)
            if url:
                lines.append(f"• {f} — {url}")
            else:
                lines.append(f"• {f} — (ссылка не задана)")
        more = ""
        if len(self.knowledge.files) > 50:
            more = f"\n…и ещё {len(self.knowledge.files) - 50}"
        self.client.send(
            user_id,
            "🔗 Ссылки на материалы в базе:\n" + "\n".join(lines) + more,
            kb_back(),
        )

    # --- Внутренние сценарии ---
    def _ask_custom_topic(self, user_id: int, typ: str) -> None:
        self.storage.set_state(user_id, {"action": "await_topic", "type": typ})
        hint = TOPIC_HINTS.get(typ, "напишите тему")
        self.client.send(user_id, f"✏️ Хорошо, {hint}.", kb_back())

    def _free_query_async(self, user_id: int, text: str) -> None:
        threading.Thread(
            target=self._run_ai,
            args=(
                user_id,
                text,
                lambda: self.ai.ask(user_id, DEFAULT_SYSTEM, text),
            ),
            daemon=True,
        ).start()

    def _generate_async(
        self,
        user_id: int,
        typ: str,
        topic: str,
        age: str = "",
        area: str = "",
    ) -> None:
        if not topic:
            self._ask_custom_topic(user_id, typ)
            return
        sys_p, prompt_tpl = PROMPTS.get(typ, PROMPTS["note"])
        age_part = f" Возраст/группа: {age}." if age else ""
        area_part = f" Образовательная область: {area}." if area else ""
        prompt = prompt_tpl.format(topic=topic, age=age_part, area=area_part)

        def request_fn():
            self.storage.set_last_request(user_id, {"sys_p": sys_p, "prompt": prompt})
            return self.ai.ask(user_id, sys_p, prompt)

        threading.Thread(
            target=self._run_ai,
            args=(user_id, prompt, request_fn),
            daemon=True,
        ).start()

    def _regenerate_async(self, user_id: int) -> None:
        req = self.storage.get_last_request(user_id)
        if not req:
            self.client.send(
                user_id,
                "Нечего перегенерировать — сначала создайте запрос.",
                kb_back(),
            )
            return
        prompt = req["prompt"] + " Предложи другой вариант."
        threading.Thread(
            target=self._run_ai,
            args=(
                user_id,
                None,
                lambda: self.ai.ask(user_id, req["sys_p"], prompt),
            ),
            daemon=True,
        ).start()

    def _transform_async(self, user_id: int, sys_p: str, user_p: str) -> None:
        threading.Thread(
            target=self._run_ai,
            args=(
                user_id,
                None,
                lambda: self.ai.ask(user_id, sys_p, user_p),
            ),
            daemon=True,
        ).start()

    def _run_ai(
        self,
        user_id: int,
        text_for_dedup: str | None,
        request_fn: Callable[[], tuple[str, bool, list[dict]]],
    ) -> None:
        if self.storage.is_busy(user_id):
            return

        ok, wait = self.storage.check_cooldown(user_id)
        is_dup = (
            text_for_dedup is not None
            and self.storage.is_duplicate(user_id, text_for_dedup)
        )

        if not ok:
            if is_dup:
                return
            self.client.send(
                user_id,
                f"⏳ Подождите {wait} сек. перед следующим запросом.",
                kb_back(),
            )
            return

        if text_for_dedup is not None:
            self.storage.remember_text(user_id, text_for_dedup)

        self.storage.set_busy(user_id, True)
        try:
            self.client.typing(user_id)
            answer, used_kb, sources = request_fn()
            final_text = self._append_sources(answer, sources)
            self.client.send(user_id, final_text, kb_after_answer())
        finally:
            self.storage.set_busy(user_id, False)
            self.storage.start_cooldown(user_id)

    @staticmethod
    def _append_sources(answer: str, sources: list[dict]) -> str:
        if not sources:
            return answer

        lines = ["📚 Источники:"]
        seen = set()
        for s in sources:
            name = s.get("name") or "файл"
            url = s.get("url")
            if (name, url) in seen:
                continue
            seen.add((name, url))
            if url:
                lines.append(f"• {name} — {url}")
            else:
                lines.append(f"• {name}")

        return answer + "\n\n" + "\n".join(lines)


# ============================= ТОЧКА ВХОДА =============================


def main() -> None:
    setup_logging()

    storage = UserStorage(
        max_history=settings.max_history,
        cooldown_seconds=settings.cooldown_seconds,
    )

    knowledge = None
    if settings.knowledge_enabled:
        knowledge = KnowledgeBase(
            folder=settings.knowledge_folder,
            chunk_size=settings.knowledge_chunk_size,
            top_k=settings.knowledge_top_k,
            max_chars=settings.knowledge_max_chars,
        )

    client = VKClient(settings.vk_token, settings.vk_group_id)
    ai = AIClient(
        settings.giga_credentials,
        settings.giga_model,
        settings.giga_verify_ssl,
        storage,
        knowledge=knowledge,
    )
    handler = Handler(
        client=client,
        ai=ai,
        storage=storage,
        knowledge=knowledge,
        admin_ids=set(settings.admin_id_list),
    )

    print("Бот с GigaChat запущен...")
    logging.info("Бот запущен. Админов: %s", len(settings.admin_id_list))

    for event in client.listen():
        try:
            handler.handle(event)
        except Exception as e:
            logging.exception("Ошибка обработки события: %s", e)


if __name__ == "__main__":
    main()