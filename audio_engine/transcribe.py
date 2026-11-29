"""Speech to text. The engine (Whisper or Qwen3-ASR) is picked per language; each model loads once, on first use."""

import re
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path

from . import backends
from .config import settings


@dataclass
class Word:
    word: str
    start: float
    end: float
    probability: float | None  # the engine's confidence in this word, 0..1; None when it gives none (Qwen3-ASR)


@dataclass
class Transcript:
    text: str
    language: str  # the language that was used or detected
    duration: float
    language_probability: float = 1.0  # < 1 only when Whisper auto-detected the language
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def backend_for(language: str) -> str:
    """The engine spec for a language: the STT_ROUTES entry if there is one, else STT_BACKEND."""
    return dict(settings.routes).get(language.strip().lower(), settings.backend)


def resolve_language(language: str, backend: str | None = None) -> str | None:
    """'en' / 'vi' / any ISO code -> that code; 'auto' -> None (the engine detects). Raises ValueError if unusable."""
    language = language.strip().lower()
    if language != "auto" and not re.fullmatch(r"[a-z]{2,3}", language):
        raise ValueError(f'Unknown language "{language}". Use an ISO code such as en or vi, or auto.')
    backends.get(backend or backend_for(language)).check_language(language)
    return None if language == "auto" else language


def is_multilingual() -> bool:
    """True when the configured engines can do Vietnamese and auto-detect, not just English."""
    try:
        resolve_language("vi")
        resolve_language("auto")
    except ValueError:
        return False
    return True


_lock = threading.Lock()  # one decode at a time keeps memory predictable on small machines


def transcribe_file(path: str | Path, language: str = "en", backend: str | None = None) -> Transcript:
    """Transcribe an audio file (wav, mp3, m4a, webm/opus ... anything FFmpeg/PyAV can decode).

    `language` is "en" by default; "vi" (or another ISO code) or "auto" need a multilingual engine.
    `backend` overrides the routing, e.g. "whisper:large-v3-turbo" or "qwen3:Qwen/Qwen3-ASR-1.7B".
    """
    spec = backend or backend_for(language)
    lang = resolve_language(language, spec)
    with _lock:
        return backends.get(spec).transcribe(str(path), lang)
