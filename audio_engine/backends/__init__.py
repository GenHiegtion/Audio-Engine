"""Speech-to-text engines. A spec is "name" or "name:model", for example "whisper:large-v3-turbo" or
"qwen3:Qwen/Qwen3-ASR-1.7B". The model part may also be a local path (a converted PhoWhisper, say).

Every engine has the same three methods:
    check_language(code)       raise ValueError if it cannot do this language ("auto" = detect)
    load()                     load the model now (otherwise the first transcribe does it)
    transcribe(path, code)     -> Transcript; code is None for auto-detect
"""

from functools import cache

from ..config import settings

ENGINES = ("whisper", "qwen3")


def parse(spec: str) -> tuple[str, str | None]:
    name, _, model = spec.strip().partition(":")
    if name not in ENGINES:
        raise ValueError(f'Unknown STT engine "{name}". Use one of: {", ".join(ENGINES)}.')
    return name, model.strip() or None


def get(spec: str):
    """One engine object per model, so "whisper" and "whisper:<WHISPER_MODEL>" share one loaded model.
    Creating it is cheap; the model itself loads on first use."""
    name, model = parse(spec)
    return _get(name, model or (settings.model if name == "whisper" else settings.qwen_model))


@cache
def _get(name: str, model: str):
    if name == "whisper":
        from .whisper import WhisperBackend

        return WhisperBackend(model)
    from .qwen3 import Qwen3Backend

    return Qwen3Backend(model, settings.qwen_aligner or None)
