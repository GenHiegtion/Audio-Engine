"""Compare STT engines on your own recordings: accuracy (WER / CER), speed, language detection.

    python -m audio_engine.bench eval/smoke/manifest.csv -b whisper:small -b qwen3:Qwen/Qwen3-ASR-0.6B
    python -m audio_engine.bench eval/smoke/assess.csv --assess --phonemes

manifest.csv (paths relative to the manifest):
    audio, language, text, category
    language is en, vi or mix (mix is sent as auto); text is what was really said, numbers written as words;
    category is free-form (read, free, accented ...) and only groups the results.
assess.csv:
    audio, target, wrong
    target is the sentence to read; wrong lists the target words that were deliberately mispronounced.

Writes per_clip.csv and summary.md to --out and prints the summary.
"""

import argparse
import csv
import gc
import sys
import statistics
import time
import unicodedata
from collections import defaultdict
from pathlib import Path

from . import backends, phonemes
from .assess import assess, target_words
from .config import settings
from .transcribe import transcribe_file


def norm(text: str) -> str:
    """Lowercase, no punctuation (apostrophes kept), Vietnamese tone marks kept."""
    text = unicodedata.normalize("NFC", text.lower().replace("’", "'"))
    return " ".join("".join(" " if unicodedata.category(c).startswith("P") and c != "'" else c for c in text).split())


def edits(ref: list, hyp: list) -> int:
    """Levenshtein distance between two sequences."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def read_manifest(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["path"] = str((path.parent / r["audio"]).resolve())
    return rows


def pct(a: float, b: float) -> str:
    return f"{100 * a / b:.1f}" if b else "-"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def release(spec: str) -> None:
    """Drop a loaded model so the next engine has the memory (several large models do not fit together)."""
    backends.get(spec)._model = None
    gc.collect()
    if "torch" in sys.modules and sys.modules["torch"].cuda.is_available():
        sys.modules["torch"].cuda.empty_cache()


def bench_stt(rows: list[dict], specs: list[str], force_language: str | None) -> tuple[list[dict], str]:
    clips, summary = [], []
    for spec in specs:
        t0 = time.perf_counter()
        backends.get(spec).load()
        load_s = time.perf_counter() - t0
        print(f"[{spec}] loaded in {load_s:.1f}s", flush=True)
        warm = rows[0]
        transcribe_file(warm["path"], "auto" if warm["language"] == "mix" else warm["language"], spec)  # first call pays one-off costs

        groups = defaultdict(lambda: {"n": 0, "werr": 0, "wref": 0, "cerr": 0, "cref": 0, "secs": [], "audio": 0.0, "lid": [0, 0], "fail": 0})
        for r in rows:
            sent = force_language or ("auto" if r["language"] == "mix" else r["language"])
            out = {"engine": spec, "audio": r["audio"], "language": r["language"], "category": r.get("category", ""), "sent_as": sent, "ref": r["text"]}
            g = groups[(r["language"], r.get("category", ""))]
            t0 = time.perf_counter()
            try:
                tr = transcribe_file(r["path"], sent, spec)
            except Exception as e:  # an engine that cannot do this language, or a broken file
                out.update(hyp="", error=f"{type(e).__name__}: {e}")
                g["fail"] += 1
                clips.append(out)
                continue
            secs = time.perf_counter() - t0
            ref, hyp = norm(r["text"]), norm(tr.text)
            werr, cerr = edits(ref.split(), hyp.split()), edits(list(ref), list(hyp))
            out.update(hyp=tr.text, detected=tr.language, wer=round(werr / max(len(ref.split()), 1), 3), cer=round(cerr / max(len(ref), 1), 3), seconds=round(secs, 2), duration=tr.duration, error="")
            clips.append(out)
            g["n"] += 1
            g["werr"] += werr
            g["wref"] += len(ref.split())
            g["cerr"] += cerr
            g["cref"] += len(ref)
            g["secs"].append(secs)
            g["audio"] += tr.duration
            if sent == "auto" and r["language"] in ("en", "vi"):
                g["lid"][0] += tr.language == r["language"]
                g["lid"][1] += 1
            print(f"  {r['audio']}: WER {out['wer']:.2f}  {secs:.1f}s  {tr.text[:70]}", flush=True)

        for (lang, cat), g in sorted(groups.items()):
            secs = g["secs"]
            summary.append([
                spec, lang, cat, g["n"], pct(g["werr"], g["wref"]), pct(g["cerr"], g["cref"]),
                f"{sum(secs) / g['audio']:.2f}" if g["audio"] else "-",
                f"{statistics.mean(secs):.2f}" if secs else "-",
                f"{sorted(secs)[int(0.9 * (len(secs) - 1))]:.2f}" if secs else "-",
                pct(*g["lid"]) if g["lid"][1] else "-", g["fail"], f"{load_s:.0f}",
            ])
        release(spec)
    header = ["engine", "language", "category", "clips", "WER %", "CER %", "RTF", "mean s", "p90 s", "lang-ID %", "failed", "load s"]
    note = "\nWER/CER: lower is better. RTF: processing time / audio length (below 1 is faster than real time).\n"
    return clips, table(header, summary) + note


def bench_assess(rows: list[dict], spec: str, with_phonemes: bool) -> tuple[list[dict], str]:
    modes = ["words"] + (["words+phonemes"] if with_phonemes else [])
    stats = {m: {"tp": 0, "fp": 0, "fn": 0, "clean": [], "faulty": [], "secs": []} for m in modes}
    clips = []
    for r in rows:
        want = target_words(r["target"])
        wrong = set(norm(r.get("wrong", "")).split())
        truth = {i for i, w in enumerate(want) if w in wrong}
        t0 = time.perf_counter()
        tr = transcribe_file(r["path"], "en", spec)
        stt_secs = time.perf_counter() - t0
        for m in modes:
            t1 = time.perf_counter()
            sounds = phonemes.check(r["path"], want) if m == "words+phonemes" else None
            res = assess(r["target"], tr, sounds)
            s = stats[m]
            s["secs"].append(stt_secs + time.perf_counter() - t1)
            flagged = {i for i, w in enumerate(res["words"]) if not w["ok"]}
            s["tp"] += len(flagged & truth)
            s["fp"] += len(flagged - truth)
            s["fn"] += len(truth - flagged)
            (s["faulty"] if truth else s["clean"]).append(res["score"])
            clips.append({
                "mode": m, "audio": r["audio"], "target": r["target"], "wrong": r.get("wrong", ""), "transcript": tr.text,
                "score": res["score"], "flagged": " ".join(res["words"][i]["word"] for i in sorted(flagged)),
                "phonemes": " ".join(f"{w['word']}:{w['phonemes']['heard']}" for w in res["words"] if "phonemes" in w),
            })
            print(f"  [{m}] {r['audio']}: score {res['score']}  flagged: {clips[-1]['flagged'] or '-'}", flush=True)

    out = []
    for m, s in stats.items():
        found = s["tp"] + s["fn"]
        out.append([
            m, pct(s["tp"], found), pct(s["tp"], s["tp"] + s["fp"]), s["fp"],
            f"{statistics.mean(s['clean']):.0f}" if s["clean"] else "-",
            f"{statistics.mean(s['faulty']):.0f}" if s["faulty"] else "-",
            f"{statistics.mean(s['secs']):.2f}",
        ])
    header = ["mode", "mistakes caught %", "flags that were right %", "false flags", "mean score (clean)", "mean score (with mistakes)", "mean s"]
    note = "\nA useful checker catches most mistakes, rarely flags clean words, and scores clean readings well above faulty ones.\n"
    return clips, table(header, out) + note


def write_csv(path: Path, rows: list[dict]) -> None:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Benchmark STT engines (or the /assess checker) on a manifest of recordings")
    p.add_argument("manifest", type=Path)
    p.add_argument("-b", "--backend", action="append", help='engine spec, repeatable: "whisper:small", "qwen3:Qwen/Qwen3-ASR-1.7B"')
    p.add_argument("--language", help="send every clip with this language (e.g. auto, to test detection) instead of its own")
    p.add_argument("--only", help="keep only rows of these languages, comma separated (e.g. vi for a Vietnamese-only model)")
    p.add_argument("--assess", action="store_true", help="the manifest is an assess.csv: measure how well mistakes are caught")
    p.add_argument("--phonemes", action="store_true", help="with --assess, also run the phoneme check and compare")
    p.add_argument("--out", type=Path, default=Path("bench-results"))
    a = p.parse_args()

    rows = read_manifest(a.manifest)
    if a.only:
        keep = {x.strip() for x in a.only.split(",")}
        rows = [r for r in rows if r.get("language") in keep]
    if not rows:
        p.error("no rows to run")
    a.out.mkdir(parents=True, exist_ok=True)
    if a.assess:
        clips, summary = bench_assess(rows, (a.backend or [settings.assess_backend])[0], a.phonemes)
    else:
        clips, summary = bench_stt(rows, a.backend or [settings.backend], a.language)
    write_csv(a.out / "per_clip.csv", clips)
    (a.out / "summary.md").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary)
    print(f"Details: {a.out / 'per_clip.csv'}")


if __name__ == "__main__":
    main()
