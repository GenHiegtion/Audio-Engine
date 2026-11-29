"""Live transcription: audio arrives in small chunks and text comes back while the person is still talking.

Whisper is not a streaming model, so this uses the usual trick (as in the whisper_streaming project):

1. Keep the audio of the current utterance in a buffer and decode the whole buffer again every `step_sec`.
2. Words that two decodes in a row agree on are *committed*: they will not change any more ("local agreement").
   The rest is *pending* and may still change. Both go out as a `partial` event.
3. A voice activity detector (Silero, shipped with faster-whisper) watches for a pause. After `endpoint_sec` of
   silence the utterance is decoded once more with the full beam and sent as a `final` event, which replaces the
   partials of that utterance. The buffer then starts afresh, so it stays short and latency does not creep up.
4. Someone who never pauses gets cut after `max_utterance_sec`, at the end of the last committed word.

The session is plain synchronous code with an injected decoder and VAD, so tests need no model. `feed` may be
called from another thread than `step` (the WebSocket reader versus the decode worker).
"""

import re
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace

import numpy as np

from .transcribe import Word

SAMPLE_RATE = 16000

# decode(audio, language or None, final) -> (words with times from the start of `audio`, language used/detected)
Decoder = Callable[[np.ndarray, str | None, bool], tuple[list[Word], str]]
# speech(audio) -> [(start, end), ...] in seconds
SpeechFinder = Callable[[np.ndarray], list[tuple[float, float]]]


@dataclass(frozen=True)
class StreamOptions:
    step_sec: float = 0.5  # decode again once this much new audio has arrived
    endpoint_sec: float = 0.6  # this much silence after speech ends the utterance
    max_utterance_sec: float = 15.0  # cut someone who never pauses
    keep_silence_sec: float = 0.5  # audio kept before speech starts, so the first word is not clipped
    max_stream_sec: float = 600.0  # audio one connection may send in total


def silero_speech(audio: np.ndarray) -> list[tuple[float, float]]:
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(audio, VadOptions(min_silence_duration_ms=100, speech_pad_ms=0, min_speech_duration_ms=120))
    return [(s["start"] / SAMPLE_RATE, s["end"] / SAMPLE_RATE) for s in spans]


def _norm(word: str) -> str:
    return re.sub(r"[^\w']", "", word.lower())


def _text(words: list[Word]) -> str:
    return " ".join(w.word for w in words)


class StreamSession:
    def __init__(self, decode: Decoder, language: str | None, speech: SpeechFinder = silero_speech, options: StreamOptions = StreamOptions()):
        self.decode = decode
        self.language = language  # None = detect, once per utterance
        self.speech = speech
        self.opt = options
        self.audio = np.zeros(0, dtype=np.float32)  # current utterance (plus any silence before it)
        self.offset = 0.0  # stream time, in seconds, of audio[0]
        self.decoded = 0  # len(audio) at the last step
        self.committed: list[Word] = []  # stable words of this utterance, in stream time
        self.pending: list[Word] = []  # the last decode's words after the committed ones
        self.carried: list[Word] = []  # words already sent as final when a long utterance was cut
        self.utterance_language: str | None = None
        self.last_language = language  # what the last decode used or detected
        self.received = 0  # samples received in total
        self._incoming: list[np.ndarray] = []
        self._odd = b""  # half a 16-bit sample left over from the last chunk
        self._lock = threading.Lock()

    # ---- input -------------------------------------------------------------------------------------------------

    def feed(self, pcm: bytes) -> None:
        """Add 16 kHz mono signed 16-bit little-endian samples."""
        pcm = self._odd + pcm
        cut = len(pcm) - len(pcm) % 2
        self._odd = pcm[cut:]
        samples = np.frombuffer(pcm[:cut], dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            self._incoming.append(samples)
            self.received += len(samples)

    @property
    def over_limit(self) -> bool:
        return self.received > self.opt.max_stream_sec * SAMPLE_RATE

    def ready(self) -> bool:
        """True when enough new audio has arrived to be worth another decode."""
        with self._lock:
            waiting = sum(len(c) for c in self._incoming)
        return len(self.audio) + waiting - self.decoded >= self.opt.step_sec * SAMPLE_RATE

    def _absorb(self) -> None:
        with self._lock:
            chunks, self._incoming = self._incoming, []
        if chunks:
            self.audio = np.concatenate([self.audio, *chunks])

    # ---- decoding ----------------------------------------------------------------------------------------------

    def step(self) -> list[dict]:
        """Decode what has arrived and return the events to send (partial and/or final)."""
        self._absorb()
        self.decoded = len(self.audio)
        return self._process()

    def _process(self) -> list[dict]:
        duration = len(self.audio) / SAMPLE_RATE
        spans = self.speech(self.audio)
        if not spans:
            if self.committed or self.pending:  # what we showed was noise after all: finish it off
                return self._finish(len(self.audio))
            self._drop(len(self.audio) - int(self.opt.keep_silence_sec * SAMPLE_RATE))
            return []
        # A pause ends the utterance. When the server falls behind, a pause can sit inside the buffer rather than
        # at its end, so look at every gap: finish at the first one and carry on with the rest.
        for (_, end), (start, _) in zip(spans, spans[1:]):
            if start - end >= self.opt.endpoint_sec:
                return self._finish(int((end + 0.2) * SAMPLE_RATE)) + self._process()
        speech_end = spans[-1][1]
        if duration - speech_end >= self.opt.endpoint_sec:
            return self._finish(min(len(self.audio), int((speech_end + 0.2) * SAMPLE_RATE)))
        if duration >= self.opt.max_utterance_sec:
            return self._cut()
        return self._partial()

    def flush(self) -> list[dict]:
        """The stream ended: finish whatever is left (without the trailing silence, where Whisper invents text)."""
        self._absorb()
        events = []
        while True:
            spans = self.speech(self.audio)
            if not spans:
                return events + (self._finish(len(self.audio)) if self.committed or self.pending else [])
            gap = next((end for (_, end), (start, _) in zip(spans, spans[1:]) if start - end >= self.opt.endpoint_sec), None)
            if gap is None:
                return events + self._finish(min(len(self.audio), int((spans[-1][1] + 0.2) * SAMPLE_RATE)))
            events += self._finish(int((gap + 0.2) * SAMPLE_RATE))

    def _shift(self, words: list[Word]) -> list[Word]:
        return [replace(w, start=round(w.start + self.offset, 2), end=round(w.end + self.offset, 2)) for w in words]

    def _run(self, audio: np.ndarray, final: bool) -> list[Word]:
        words, language = self.decode(audio, self.language or self.utterance_language, final)
        # with auto-detect, lock the language once the utterance is long enough to judge
        if self.language is None and self.utterance_language is None and len(audio) >= SAMPLE_RATE:
            self.utterance_language = language
        self.last_language = language
        return self._shift(words)

    def _partial(self) -> list[dict]:
        tail = self._new(self._run(self.audio, final=False))
        agree = 0
        while agree < min(len(tail), len(self.pending)) and _norm(tail[agree].word) == _norm(self.pending[agree].word):
            agree += 1
        self.committed += tail[:agree]
        self.pending = tail[agree:]
        return [self._partial_event()]

    def _new(self, words: list[Word]) -> list[Word]:
        """Drop the words we already have: the buffer still holds the committed audio, and after a cut its edge
        may hold the tail of a word that was already sent."""
        known = self.committed or self.carried
        if not known:
            return words
        tail = [w for w in words if w.start >= known[-1].end - 0.1]
        for n in range(min(5, len(known), len(tail)), 0, -1):  # same words, slightly shifted timings
            if [_norm(w.word) for w in known[-n:]] == [_norm(w.word) for w in tail[:n]]:
                return tail[n:]
        return tail

    def _partial_event(self) -> dict:
        committed, pending = _text(self.committed), _text(self.pending)
        return {"type": "partial", "text": " ".join(t for t in (committed, pending) if t), "committed": committed, "pending": pending}

    def _final_event(self, words: list[Word]) -> dict:
        return {
            "type": "final",
            "text": _text(words),
            "start": words[0].start,
            "end": words[-1].end,
            "language": self.last_language,
            "words": [asdict(w) for w in words],
        }

    def _finish(self, cut: int) -> list[dict]:
        """End the utterance at sample `cut`: decode it once more, carefully, and start a new one."""
        shown = bool(self.committed or self.pending)
        words = self._run(self.audio[:cut], final=True)
        if self.carried:
            self.committed = []
            words = self._new(words)
        self._drop(cut)
        self.committed, self.pending, self.carried, self.utterance_language = [], [], [], None
        if words:
            return [self._final_event(words)]
        return [{"type": "partial", "text": "", "committed": "", "pending": ""}] if shown else []

    def _cut(self) -> list[dict]:
        """A long utterance with no pause: send what is committed as final and carry on from there."""
        # nothing agreed yet: take the latest guess except its last word, which may be only half spoken
        words = self.committed or self.pending[:-1]
        if not words:
            if len(self.audio) < 2 * self.opt.max_utterance_sec * SAMPLE_RATE:
                return self._partial()
            return self._finish(len(self.audio))
        self._drop(int((words[-1].end - self.offset) * SAMPLE_RATE))
        self.committed, self.pending, self.carried = [], [], (self.carried + words)[-5:]
        return [self._final_event(words)]

    def _drop(self, samples: int) -> None:
        samples = max(0, min(samples, len(self.audio)))
        self.audio = self.audio[samples:]
        self.offset = round(self.offset + samples / SAMPLE_RATE, 3)
        self.decoded = max(0, self.decoded - samples)
