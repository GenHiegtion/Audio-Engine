"""Compare what the learner said (from Whisper) with the sentence they were asked to read.

The text-level check finds missing, wrong and unclear words. Whisper tends to auto-correct mispronounced
words, so it misses subtle sound errors; pass `phonemes` (from phonemes.check) to also catch those.
"""

import re
from difflib import SequenceMatcher

from .phonemes import OK_FROM
from .transcribe import Transcript

UNCLEAR_BELOW = 0.45  # Whisper confidence under which a matching word still counts as unclear


def normalize(word: str) -> str:
    return re.sub(r"[^a-z0-9']", "", word.lower().replace("’", "'"))


def tokenize(text: str) -> list[str]:
    return [w for w in (normalize(t) for t in text.split()) if w]


def target_words(target: str) -> list[str]:
    """The target's words as they are compared (and phonemised): lowercase, punctuation removed."""
    return [normalize(t) for t in target.split() if normalize(t)]


def assess(target: str, transcript: Transcript, phonemes: list[dict] | None = None) -> dict:
    """Returns {score, words:[{word, ok, tip, score, error}], extra, summary, transcript}.

    Per word, `score` is 0..100 and `error` a short machine-readable reason (None when fine):
    "missing", "heard:<word>", "unclear", or "sounds:/<expected>/-><heard>" from the phoneme check.

    With `phonemes` (one entry per target word, from phonemes.check) each word also gets a `phonemes` field,
    a word Whisper accepted but whose sounds were off is flagged, and the score is half words, half sounds.
    """
    shown = [t for t in target.split() if normalize(t)]  # keep original spelling for display
    want = [normalize(t) for t in shown]
    heard_words = [(normalize(w.word), 1.0 if w.probability is None else w.probability) for w in transcript.words if normalize(w.word)]
    if not heard_words:  # fall back to plain text when word timings are missing
        heard_words = [(w, 1.0) for w in tokenize(transcript.text)]
    heard = [h for h, _ in heard_words]

    out: list[dict] = [{"word": s, "ok": False, "tip": "", "error": None} for s in shown]
    credit = [0.0] * len(want)  # how much of each word the learner earned
    extra: list[str] = []

    for op, i1, i2, j1, j2 in SequenceMatcher(None, want, heard, autojunk=False).get_opcodes():
        if op == "equal":
            for k in range(i2 - i1):
                prob = heard_words[j1 + k][1]
                if prob >= UNCLEAR_BELOW:
                    out[i1 + k]["ok"] = True
                    credit[i1 + k] = 0.7 + 0.3 * prob
                else:
                    out[i1 + k]["tip"] = "Hard to hear. Say it a little slower and clearer."
                    out[i1 + k]["error"] = "unclear"
                    credit[i1 + k] = 0.5
        elif op in ("replace", "delete"):
            for k in range(i2 - i1):
                j = j1 + k
                if op == "replace" and j < j2:
                    out[i1 + k]["tip"] = f'Heard "{heard[j]}". Try "{want[i1 + k]}" again, slowly.'
                    out[i1 + k]["error"] = f"heard:{heard[j]}"
                else:
                    out[i1 + k]["tip"] = "This word was missing."
                    out[i1 + k]["error"] = "missing"
            if op == "replace" and (j2 - j1) > (i2 - i1):
                extra.extend(heard[j1 + (i2 - i1) : j2])
        else:  # insert
            extra.extend(heard[j1:j2])

    if phonemes is not None and heard:
        for k, ph in enumerate(phonemes[: len(out)]):
            out[k]["phonemes"] = {"expected": ph["expected"], "heard": ph["heard"], "score": round(100 * ph["score"])}
            if out[k]["ok"] and ph["score"] < OK_FROM:
                out[k]["ok"] = False
                out[k]["tip"] = ph["tip"] or "Some sounds were unclear. Listen and try again."
                out[k]["error"] = f"sounds:/{ph['expected']}/->/{ph['heard']}/"
            credit[k] = 0.5 * credit[k] + 0.5 * ph["score"]

    for k, word in enumerate(out):
        word["score"] = round(100 * credit[k])
    score = round(100 * sum(credit) / len(want)) if want else 0
    if not want:
        summary = "No target sentence was given."
    elif not heard:
        summary = "I could not hear anything. Check your microphone and try again."
    elif score >= 95:
        summary = "Excellent! Every word was clear."
    elif score >= 75:
        summary = "Good effort. Work on the highlighted words."
    else:
        summary = "Keep practising. Listen first, then repeat slowly."
    return {
        "score": score,
        "words": out,
        "extra": extra,
        "summary": summary,
        "transcript": transcript.text,
        "heard_words": [w.__dict__ for w in transcript.words],  # timings and confidence, so callers need no second decode
    }
