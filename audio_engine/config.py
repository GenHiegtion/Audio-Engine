import os
from dataclasses import dataclass


def _routes(raw: str) -> tuple[tuple[str, str], ...]:
    """"vi=qwen3,auto=qwen3:Qwen/Qwen3-ASR-1.7B" -> (("vi", "qwen3"), ("auto", "qwen3:Qwen/Qwen3-ASR-1.7B"))."""
    pairs = (p.split("=", 1) for p in raw.split(",") if "=" in p)
    return tuple((k.strip().lower(), v.strip()) for k, v in pairs if k.strip() and v.strip())


@dataclass(frozen=True)
class Settings:
    # Which engine /stt uses: "whisper" or "qwen3", optionally with a model ("whisper:large-v3-turbo",
    # "qwen3:Qwen/Qwen3-ASR-1.7B"). STT_ROUTES picks a different engine per language, e.g. "vi=qwen3,auto=qwen3".
    backend: str = os.environ.get("STT_BACKEND", "whisper")
    routes: tuple[tuple[str, str], ...] = _routes(os.environ.get("STT_ROUTES", ""))
    # /assess needs per-word confidence, which only Whisper gives, so it keeps Whisper unless told otherwise.
    assess_backend: str = os.environ.get("ASSESS_BACKEND", "whisper")
    # Engines the /compare page may pick by name (/stt?engine=turbo). Only these load, so callers cannot make the
    # server download arbitrary models. PhoWhisper must be converted first (scripts/convert_phowhisper.sh).
    compare_engines: tuple[tuple[str, str], ...] = _routes(os.environ.get(
        "COMPARE_ENGINES", "turbo=whisper:large-v3-turbo,medium.en=whisper:medium.en,phowhisper=whisper:models/phowhisper-medium"
    ))

    # faster-whisper model name or a local path. "base.en" is a good CPU default for English
    # (tiny.en is faster, small.en / medium.en are more accurate).
    model: str = os.environ.get("WHISPER_MODEL", "base.en")
    device: str = os.environ.get("WHISPER_DEVICE", "auto")  # auto | cpu | cuda
    compute_type: str = os.environ.get("WHISPER_COMPUTE_TYPE", "int8")  # int8 is fast on CPU
    beam_size: int = int(os.environ.get("WHISPER_BEAM_SIZE", "5"))

    # Qwen3-ASR (pip install -e ".[qwen]"). The aligner adds word timings; leave it empty to skip it.
    qwen_model: str = os.environ.get("QWEN_MODEL", "Qwen/Qwen3-ASR-0.6B")
    qwen_aligner: str = os.environ.get("QWEN_ALIGNER", "")
    qwen_device: str = os.environ.get("QWEN_DEVICE", "auto")  # auto | cpu | cuda | mps

    # Phoneme check for /assess (pip install -e ".[phoneme]", plus the espeak-ng program).
    phoneme_scoring: bool = os.environ.get("PHONEME_SCORING", "0").lower() in ("1", "true", "yes")
    phoneme_model: str = os.environ.get("PHONEME_MODEL", "facebook/wav2vec2-lv-60-espeak-cv-ft")

    # Load the models at startup instead of on the first request (which then waits ~20 s on a T4).
    preload: bool = os.environ.get("PRELOAD", "0").lower() in ("1", "true", "yes")

    # Live transcription over WebSocket (/stt/stream). It needs a Whisper engine; STREAM_ROUTES picks one per
    # language like STT_ROUTES (default: whatever /stt uses). Partials decode greedily (beam 1) for speed; the
    # final pass of each utterance uses WHISPER_BEAM_SIZE.
    stream_routes: tuple[tuple[str, str], ...] = _routes(os.environ.get("STREAM_ROUTES", ""))
    stream_beam_size: int = int(os.environ.get("STREAM_BEAM_SIZE", "1"))
    stream_step_sec: float = float(os.environ.get("STREAM_STEP_SEC", "0.5"))
    stream_endpoint_sec: float = float(os.environ.get("STREAM_ENDPOINT_SEC", "0.6"))
    stream_max_utterance_sec: float = float(os.environ.get("STREAM_MAX_UTTERANCE_SEC", "15"))
    stream_max_minutes: float = float(os.environ.get("STREAM_MAX_MINUTES", "10"))
    stream_max_sessions: int = int(os.environ.get("STREAM_MAX_SESSIONS", "4"))  # one T4 keeps up with about 3-4

    # When set, /stt, /assess and /stt/stream need this key: header `X-API-Key: <key>` or `Authorization: Bearer
    # <key>`, or `?key=<key>` (browsers cannot set headers on a WebSocket). Empty = open, fine on localhost.
    api_key: str = os.environ.get("API_KEY", "")

    # LLM on top of the transcripts (POST /chat), for trying the speak -> transcribe -> reply loop. Gemini only.
    gemini_api_key: str = os.environ.get("GEMINI_API_KEY", "")
    # Default model: an alias that follows the newest Flash-Lite (about 1 s a reply; full Flash took 25 s or more on the
    # free tier in Nov 2026). GEMINI_MODELS lists what /chat callers may pick instead; others are refused.
    gemini_model: str = os.environ.get("GEMINI_MODEL", "gemini-flash-lite-latest")
    gemini_models: tuple[str, ...] = tuple(m.strip() for m in os.environ.get(
        "GEMINI_MODELS", "gemini-flash-lite-latest,gemini-3.5-flash-lite,gemini-3-flash-preview,gemini-3.6-flash,gemini-3.5-flash,gemini-flash-latest"
    ).split(",") if m.strip())
    llm_system_prompt: str = os.environ.get("LLM_SYSTEM_PROMPT", (
        "You are Talkwise, a friendly English speaking partner for Vietnamese learners. "
        "The user's messages come from speech-to-text, so ignore small transcription slips and missing punctuation. "
        "Reply in one to three short sentences of simple, natural English, then ask one follow-up question to keep "
        "the conversation going. If the learner made a clear grammar or word-choice mistake, add one last line that "
        "starts with 'Tip:' and shows the corrected sentence. If the learner speaks Vietnamese, answer in English and "
        "gently encourage them to try in English."
    ))

    max_upload_mb: int = int(os.environ.get("MAX_UPLOAD_MB", "25"))
    cors_origins: tuple[str, ...] = tuple(
        o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:5173,http://localhost:5174,http://localhost:8010").split(",") if o.strip()
    )


settings = Settings()
