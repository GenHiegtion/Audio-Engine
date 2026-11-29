"""Whisper through faster-whisper (CTranslate2). Runs well on CPU with int8."""

from ..config import settings


class WhisperBackend:
    def __init__(self, model: str):
        self.model = model  # a faster-whisper name (base.en, small, large-v3-turbo ...) or a local CTranslate2 folder
        self._model = None

    def check_language(self, language: str) -> None:
        # Models named *.en only know English; the others (tiny, base, small, medium, large-v3) know ~99 languages.
        if language != "en" and self.model.endswith(".en"):
            raise ValueError(
                f"The model {self.model} only understands English. Set WHISPER_MODEL to a multilingual one "
                f"(small is a good start) or route {language} to qwen3 with STT_ROUTES."
            )

    def load(self):
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model, device=settings.device, compute_type=settings.compute_type)
        return self._model

    def transcribe(self, path: str, language: str | None):
        from ..transcribe import Transcript, Word

        segments, info = self.load().transcribe(
            path,
            language=language,
            beam_size=settings.beam_size,
            word_timestamps=True,
            vad_filter=True,  # drop silence so Whisper does not invent words for it
            condition_on_previous_text=False,
        )
        words: list[Word] = []
        parts: list[str] = []
        for seg in segments:  # the generator does the real work here
            parts.append(seg.text.strip())
            for w in seg.words or []:
                words.append(Word(word=w.word.strip(), start=round(w.start, 2), end=round(w.end, 2), probability=round(w.probability, 3)))
        return Transcript(
            text=" ".join(p for p in parts if p),
            language=info.language,
            duration=round(info.duration, 2),
            language_probability=round(info.language_probability, 3) if language is None else 1.0,
            words=words,
        )

    def decode(self, audio, language: str | None, beam_size: int, temperature=(0.0,)):
        """Decode 16 kHz mono float32 samples for streaming. No VAD here: the stream runs its own.
        Returns (words, language); word times are seconds from the start of `audio`.

        Output is capped by the audio's length: a model that starts looping ("lúc lúc lúc ...") would otherwise
        generate hundreds of tokens and hold the GPU for seconds, stalling every other stream."""
        from ..transcribe import Word

        seconds = len(audio) / 16000
        segments, info = self.load().transcribe(
            audio,
            language=language,
            beam_size=beam_size,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
            temperature=list(temperature),
            max_new_tokens=min(440, int(20 + 15 * seconds)),  # ~15 tokens a second is plenty, even for Vietnamese
        )
        words = [
            Word(word=w.word.strip(), start=round(w.start, 2), end=round(w.end, 2), probability=round(w.probability, 3))
            for seg in segments
            if plausible(seg)
            for w in seg.words or []
            if w.word.strip()
        ]
        return words, info.language


def plausible(seg) -> bool:
    """False for an invented segment. After the real speech ends, some models (PhoWhisper especially) keep going
    and squeeze whole made-up sentences into the last few hundred milliseconds: 20 words in 0.2 s. People say
    3-5 words a second, so more than 8 is not speech."""
    n = len(seg.words or [])
    return n <= 2 or n / max(seg.end - seg.start, 0.05) <= 8
