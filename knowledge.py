"""База знаний: загрузка методических материалов, нарезка на чанки и поиск."""

import logging
import math
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

log = logging.getLogger(__name__)

STOPWORDS = {
    "и", "в", "во", "не", "что", "он", "на", "я", "с", "со", "как", "а", "то",
    "все", "она", "так", "его", "но", "да", "ты", "к", "у", "же", "вы", "за",
    "бы", "по", "только", "ее", "мне", "было", "вот", "от", "меня", "еще",
    "нет", "о", "из", "ему", "теперь", "когда", "даже", "ну", "вдруг", "ли",
    "если", "уже", "или", "ни", "быть", "был", "него", "до", "вас", "нибудь",
    "опять", "уж", "вам", "ведь", "там", "потом", "себя", "ничего", "ей",
    "может", "они", "тут", "где", "есть", "надо", "ней", "для", "мы", "тебя",
    "их", "чем", "была", "сам", "чтоб", "без", "будто", "чего", "раз", "тоже",
    "себе", "под", "будет", "ж", "тогда", "кто", "этот", "того", "потому",
    "этого", "какой", "совсем", "ним", "здесь", "этом", "один", "почти",
    "мой", "тем", "чтобы", "нее", "сейчас", "были", "куда", "зачем", "всех",
    "никогда", "можно", "при", "наконец", "два", "об", "другой", "хоть",
    "после", "над", "больше", "тот", "через", "эти", "нас", "про", "всего",
    "них", "какая", "много", "разве", "три", "эту", "моя", "хорошо", "свою",
    "этой", "перед", "иногда", "лучше", "чуть", "том", "нельзя", "такой",
    "им", "более", "всегда", "конечно", "всю", "между",
}

TOKEN_RE = re.compile(r"[а-яёa-z0-9]+", re.IGNORECASE)
SUPPORTED_EXTS = {".txt", ".md", ".csv", ".docx", ".pdf"}
URL_SIDECAR_SUFFIX = ".url"


def tokenize(text: str) -> list[str]:
    tokens = [t.lower() for t in TOKEN_RE.findall(text or "")]
    return [t for t in tokens if len(t) >= 3 and t not in STOPWORDS]


class KnowledgeBase:
    """Локальная база знаний: чанки + поиск по ключевым словам + источники."""

    def __init__(
        self,
        folder: str,
        chunk_size: int = 900,
        top_k: int = 4,
        max_chars: int = 4000,
    ):
        self.folder = Path(folder)
        self.chunk_size = chunk_size
        self.top_k = top_k
        self.max_chars = max_chars

        self.chunks: list[dict] = []
        self.files: list[str] = []
        self._source_urls: dict[str, str | None] = {}
        self._load()

    def reload(self) -> None:
        self.chunks = []
        self.files = []
        self._source_urls = {}
        self._load()
        log.info(
            "KnowledgeBase reloaded: %s chunks, %s files",
            len(self.chunks), len(self.files),
        )

    def _load(self) -> None:
        if not self.folder.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            print(f"📁 Создана папка базы знаний: {self.folder}")
            return

        for path in sorted(self.folder.rglob("*")):
            if not path.is_file() or path.name.startswith("."):
                continue
            ext = path.suffix.lower()
            if ext not in SUPPORTED_EXTS:
                continue
            try:
                text = self._read_file(path)
            except Exception as e:
                log.warning("Не удалось прочитать %s: %s", path.name, e)
                print(f"⚠️ Не удалось прочитать {path.name}: {e}")
                continue
            if not text or not text.strip():
                log.warning("Пустой текст в файле %s (возможно, скан без OCR)", path.name)
                continue

            rel = str(path.relative_to(self.folder))
            url = self._read_sidecar_url(path)
            self.files.append(rel)
            self._source_urls[rel] = url
            self._add_document(rel, text, url)

        print(
            f"📚 База знаний: {len(self.chunks)} чанков, "
            f"{len(self.files)} файлов"
        )

    def _read_sidecar_url(self, path: Path) -> str | None:
        sidecar = path.with_name(path.name + URL_SIDECAR_SUFFIX)
        if sidecar.exists():
            try:
                url = sidecar.read_text(encoding="utf-8").strip()
                return url or None
            except Exception:
                return None
        return None

    def _read_file(self, path: Path) -> str:
        ext = path.suffix.lower()
        if ext in (".txt", ".md", ".csv"):
            return path.read_text(encoding="utf-8", errors="ignore")
        if ext == ".docx":
            try:
                from docx import Document
            except ImportError:
                raise RuntimeError("Не установлена библиотека python-docx. Выполните: pip install python-docx")
            doc = Document(str(path))
            parts = []
            for p in doc.paragraphs:
                if p.text.strip():
                    parts.append(p.text)
            for table in doc.tables:
                for row in table.rows:
                    parts.append(" | ".join(c.text.strip() for c in row.cells))
            return "\n".join(parts)
        if ext == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                raise RuntimeError("Не установлена библиотека pypdf. Выполните: pip install pypdf")
            reader = PdfReader(str(path))
            return "\n".join((pg.extract_text() or "") for pg in reader.pages)
        raise ValueError(f"Неподдерживаемый формат: {ext}")

    def _add_document(self, source: str, text: str, source_url: str | None = None) -> None:
        text = text.strip()
        if not text:
            return
        for chunk in self._split(text):
            tokens = tokenize(chunk)
            if not tokens:
                continue
            self.chunks.append({
                "source": source,
                "source_url": source_url,
                "text": chunk,
                "token_counts": Counter(tokens),
                "token_set": set(tokens),
            })

    def _split(self, text: str) -> Iterable[str]:
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        buf = ""
        for p in paragraphs:
            if len(p) > self.chunk_size:
                if buf:
                    yield buf
                    buf = ""
                sentences = re.split(r"(?<=[.!?])\s+", p)
                sbuf = ""
                for s in sentences:
                    if sbuf and len(sbuf) + len(s) + 1 > self.chunk_size:
                        yield sbuf.strip()
                        sbuf = s
                    else:
                        sbuf += (" " if sbuf else "") + s
                if sbuf:
                    yield sbuf.strip()
                continue
            if buf and len(buf) + len(p) + 2 > self.chunk_size:
                yield buf
                buf = p
            else:
                buf += ("\n\n" if buf else "") + p
        if buf:
            yield buf

    def search(self, query: str, top_k: int | None = None) -> list[dict]:
        top_k = top_k or self.top_k
        q_tokens = tokenize(query)
        if not q_tokens or not self.chunks:
            return []
        q_set = set(q_tokens)

        scored: list[tuple[float, int, dict]] = []
        for i, c in enumerate(self.chunks):
            overlap = len(q_set & c["token_set"])
            if overlap == 0:
                continue
            tf = sum(c["token_counts"].get(t, 0) for t in q_set)
            score = (overlap / len(q_set)) + 0.3 * math.log(1 + tf)
            scored.append((score, i, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [c for _, _, c in scored[:top_k]]

    def build_context(self, query: str) -> tuple[str, list[dict]]:
        found = self.search(query)
        if not found:
            return "", []

        parts: list[str] = []
        total = 0
        sources_map: dict[str, dict] = {}

        for c in found:
            piece = f"[{c['source']}]\n{c['text']}"
            if total + len(piece) > self.max_chars:
                break
            parts.append(piece)
            total += len(piece)

            src = c["source"]
            if src not in sources_map:
                url = c.get("source_url") or self._source_urls.get(src)
                sources_map[src] = {"name": src, "url": url}

        return "\n\n---\n\n".join(parts), list(sources_map.values())

    def stats(self) -> dict:
        return {
            "files": len(self.files),
            "chunks": len(self.chunks),
            "folder": str(self.folder),
        }