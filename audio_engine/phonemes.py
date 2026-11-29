"""Phoneme-level check for /assess: catches "think" said as "sink", which a word-level check passes.

How it works:
  1. espeak-ng turns each target word into the phonemes a speaker should produce (en-us, IPA).
  2. A wav2vec2 phoneme recogniser (facebook/wav2vec2-lv-60-espeak-cv-ft) writes down the phonemes it hears,
     without knowing the target, so it does not auto-correct the way Whisper does.
  3. The two sequences are aligned; each word gets the share of its phonemes that were produced.

Recognisers are noisy on vowels, so close vowels count as the same sound (see SAME). The thresholds are first
guesses: calibrate them on real learner recordings before trusting the scores.
Needs: pip install -e ".[phoneme]" and the espeak-ng program (brew / apt install espeak-ng).
"""

import json
import shutil
import subprocess
import threading
from pathlib import Path

from .config import settings

OK_FROM = 0.75  # a word whose phoneme score is below this is flagged, even if Whisper heard the right word
SAMPLE_RATE = 16000

# Sounds a recogniser mixes up even for native speakers. Each maps to one canonical symbol before comparing.
SAME = {
    "ɐ": "ə", "ʌ": "ə", "ɜ": "ə",
    "ɜː": "ɚ", "ɝ": "ɚ",
    "ᵻ": "ɪ", "i": "ɪ",
    "i:": "iː",
    "u": "uː", "u:": "uː",
    "ɑː": "ɑ", "ɒ": "ɑ", "ɔ": "ɑ", "ɔː": "ɑ", "a": "ɑ", "aː": "ɑ",
    "e": "ɛ", "eː": "ɛ",
    "o": "oʊ", "oː": "oʊ", "əʊ": "oʊ",
    "r": "ɹ", "ʁ": "ɹ",
    "ɫ": "l", "ɭ": "l", "l̩": "l", "n̩": "n",
    "g": "ɡ",
}
FLAP = {"ɾ": {"t", "d"}}  # American "water": the flap may come out as /t/ or /d/
# Units that glue two sounds together are split, so "car" is k-ɑ-ɹ on both sides however it was tokenised.
SPLIT = {"əl": ["ə", "l"], "aɪɚ": ["aɪ", "ɚ"], "aɪə": ["aɪ", "ə"]}


def canonical(unit: str) -> list[str]:
    unit = unit.replace("ˈ", "").replace("ˌ", "")
    if not unit:
        return []
    if unit in SPLIT:
        return [x for u in SPLIT[unit] for x in canonical(u)]
    if len(unit) > 1 and unit.endswith("ɹ"):  # ɑːɹ, ɔːɹ, ɪɹ, ɛɹ, ʊɹ -> vowel + ɹ
        return canonical(unit[:-1]) + ["ɹ"]
    return [SAME.get(unit, unit)]


def same(a: str, b: str) -> bool:
    return a == b or b in FLAP.get(a, ()) or a in FLAP.get(b, ())


def expected(words: list[str]) -> list[list[str]]:
    """The phonemes for each word (American English), from espeak-ng."""
    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe is None:
        raise RuntimeError("Phoneme scoring needs the espeak-ng program (brew install espeak-ng / apt install espeak-ng).")
    out = subprocess.run(
        [exe, "-q", "--ipa", "--sep=_", "-v", "en-us"], input="\n".join(words), capture_output=True, text=True, check=True
    ).stdout.strip().splitlines()
    if len(out) != len(words):  # espeak joined or split a line; fall back to one call per word
        return [x for w in words for x in expected([w])] if len(words) > 1 else [[]]
    return [[p for unit in line.replace(" ", "_").split("_") for p in canonical(unit)] for line in out]


def align(want: list[list[str]], heard: list[str]) -> list[dict]:
    """Align heard phonemes with each word's expected ones. Returns per word: score, heard, problems."""
    flat = [(i, p) for i, ps in enumerate(want) for p in ps]
    n, m = len(flat), len(heard)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 0 if same(flat[i - 1][1], heard[j - 1]) else 1
            cost[i][j] = min(cost[i - 1][j - 1] + sub, cost[i - 1][j] + 1, cost[i][j - 1] + 1)

    words = [{"good": 0, "inserted": 0, "heard": [], "problems": []} for _ in want]
    i, j = n, m
    while i or j:  # walk back through the table, preferring match/substitute
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (0 if same(flat[i - 1][1], heard[j - 1]) else 1):
            w, p = flat[i - 1]
            words[w]["heard"].insert(0, heard[j - 1])
            if same(p, heard[j - 1]):
                words[w]["good"] += 1
            else:
                words[w]["problems"].insert(0, ("sub", p, heard[j - 1]))
            i, j = i - 1, j - 1
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            w, p = flat[i - 1]
            words[w]["problems"].insert(0, ("missing", p, ""))
            i -= 1
        else:  # an extra sound; it counts against a word only when it falls inside that word
            before = flat[i - 1][0] if i else None
            after = flat[i][0] if i < n else None
            if before is not None and before == after:
                words[before]["inserted"] += 1
                words[before]["heard"].insert(0, heard[j - 1])
            j -= 1

    out = []
    for ps, w in zip(want, words):
        total = len(ps) + w["inserted"]
        out.append({
            "expected": "".join(ps),
            "heard": "".join(w["heard"]),
            "score": round(w["good"] / total, 2) if total else 1.0,
            "tip": tip(w["problems"]),
        })
    return out


def tip(problems: list[tuple[str, str, str]]) -> str:
    if not problems:
        return ""
    kind, want, got = problems[0]
    if kind == "sub":
        return f"Sounds like /{got}/ instead of /{want}/."
    return f"The /{want}/ sound was missing."


class Recogniser:
    """wav2vec2 CTC phoneme recogniser; loads once, on first use."""

    def __init__(self, model: str):
        self.model_name = model
        self._loaded = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._loaded is None:
                import torch
                from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

                # Read vocab.json directly: the model's own tokenizer class insists on the phonemizer package.
                local = Path(self.model_name) / "vocab.json"
                if local.exists():
                    vocab_file = local
                else:
                    from huggingface_hub import hf_hub_download

                    vocab_file = hf_hub_download(self.model_name, "vocab.json")
                vocab = json.loads(Path(vocab_file).read_text())
                device = "cuda" if torch.cuda.is_available() else "cpu"
                model = Wav2Vec2ForCTC.from_pretrained(self.model_name).to(device).eval()
                self._loaded = (Wav2Vec2FeatureExtractor.from_pretrained(self.model_name), model, {i: t for t, i in vocab.items()}, device)
        return self._loaded

    def recognise(self, path: str) -> list[str]:
        import torch
        from faster_whisper import decode_audio

        features, model, id_to_unit, device = self.load()
        audio = decode_audio(path, sampling_rate=SAMPLE_RATE)
        inputs = features(audio, sampling_rate=SAMPLE_RATE, return_tensors="pt").input_values.to(device)
        with torch.no_grad():
            ids = model(inputs).logits.argmax(-1)[0].tolist()
        units, last = [], None
        for i in ids:  # CTC: collapse repeats, drop blanks and special tokens
            if i != last and not id_to_unit.get(i, "<").startswith("<"):
                units.append(id_to_unit[i])
            last = i
        return [p for u in units for p in canonical(u)]


_recogniser: Recogniser | None = None


def check(path: str, words: list[str]) -> list[dict]:
    """One result per target word: {expected, heard, score 0..1, tip}."""
    global _recogniser
    if _recogniser is None:
        _recogniser = Recogniser(settings.phoneme_model)
    return align(expected(words), _recogniser.recognise(path))
