"""Qwen3-ASR (0.6B / 1.7B) through the qwen-asr package. Install with: pip install -e ".[qwen]".

It handles Vietnamese and mixed Vietnamese-English speech better than Whisper's one-language-per-clip
decoding, but gives no per-word confidence, and word timings only with the separate forced aligner
(QWEN_ALIGNER=Qwen/Qwen3-ForcedAligner-0.6B). A GPU is strongly recommended; on CPU it runs in float32.
"""

from ..config import settings

# ISO code -> the language name qwen-asr expects (its SUPPORTED_LANGUAGES list).
LANGUAGES = {
    "zh": "Chinese", "en": "English", "yue": "Cantonese", "ar": "Arabic", "de": "German", "fr": "French",
    "es": "Spanish", "pt": "Portuguese", "id": "Indonesian", "it": "Italian", "ko": "Korean", "ru": "Russian",
    "th": "Thai", "vi": "Vietnamese", "ja": "Japanese", "tr": "Turkish", "hi": "Hindi", "ms": "Malay",
    "nl": "Dutch", "sv": "Swedish", "da": "Danish", "fi": "Finnish", "pl": "Polish", "cs": "Czech",
    "fil": "Filipino", "fa": "Persian", "el": "Greek", "ro": "Romanian", "hu": "Hungarian", "mk": "Macedonian",
}
CODES = {name.lower(): code for code, name in LANGUAGES.items()}
SAMPLE_RATE = 16000


class Qwen3Backend:
    def __init__(self, model: str, aligner: str | None = None):
        self.model = model
        self.aligner = aligner
        self._model = None

    def check_language(self, language: str) -> None:
        if language != "auto" and language not in LANGUAGES:
            raise ValueError(f"Qwen3-ASR does not support {language}. Supported: {', '.join(sorted(LANGUAGES))} or auto.")

    def load(self):
        if self._model is None:
            import torch
            from qwen_asr import Qwen3ASRModel

            device = settings.qwen_device
            if device == "auto":
                device = "cuda:0" if torch.cuda.is_available() else "cpu"
            if device.startswith("cuda"):  # T4 / P100 have no fast bfloat16
                dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            else:
                dtype = torch.float32
            extra = {}
            if self.aligner:
                extra = {"forced_aligner": self.aligner, "forced_aligner_kwargs": {"dtype": dtype, "device_map": device}}
            self._model = Qwen3ASRModel.from_pretrained(
                self.model, dtype=dtype, device_map=device, max_inference_batch_size=8, max_new_tokens=512, **extra
            )
        return self._model

    def transcribe(self, path: str, language: str | None):
        from faster_whisper import decode_audio  # PyAV decodes webm/opus, which qwen-asr's own loader cannot

        from ..transcribe import Transcript, Word

        audio = decode_audio(path, sampling_rate=SAMPLE_RATE)
        result = self.load().transcribe(
            audio=(audio, SAMPLE_RATE),
            language=LANGUAGES[language] if language else None,
            return_time_stamps=bool(self.aligner),
        )[0]
        detected = (result.language or "").split(",")[0].strip().lower()  # "Vietnamese,English" for mixed speech
        words = [
            Word(word=it.text, start=round(float(it.start_time), 2), end=round(float(it.end_time), 2), probability=None)
            for it in (result.time_stamps or [])
        ]
        return Transcript(
            text=(result.text or "").strip(),
            language=language or CODES.get(detected, detected),
            duration=round(len(audio) / SAMPLE_RATE, 2),
            words=words,
        )
