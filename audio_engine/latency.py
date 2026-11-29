"""Automatic latency test: how long each engine takes on this machine (made for a Kaggle T4).

    python -m audio_engine.latency                                   # every ready engine in COMPARE_ENGINES
    python -m audio_engine.latency -e turbo -e phowhisper --budget 5=1.0 --budget 10=1.5

No recordings needed: it speaks a few sentences with espeak-ng (English and Vietnamese), joins them into clips of
each --durations length, and times them. Latency depends on audio length, model and settings far more than on the
voice, so a robotic voice is fine here; accuracy is what audio_engine.bench is for.

Measures, per engine:
  cold start   model load + first decode (what the first user after a restart waits)
  warm         p50 / p90 / max seconds and RTF for each clip length and language
  concurrent   latency when N requests arrive together; one decode runs at a time, so the rest queue
  GPU memory   from nvidia-smi, after the model loads

--budget LEN=SECONDS fails the run (exit code 1) when warm p90 for LEN-second clips exceeds SECONDS.
Writes runs.csv and latency.md to --out and prints the report.
"""

import argparse
import math
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import backends
from .bench import release, table, write_csv
from .config import settings
from .transcribe import transcribe_file

SAMPLE_RATE = 16000
SENTENCES = {
    "en": [
        "I would like a cup of coffee, please.",
        "Could you tell me the way to the train station?",
        "She usually goes to the gym after work.",
        "We are going to visit our grandparents this weekend.",
        "The weather is getting colder every day.",
    ],
    "vi": [
        "Tôi muốn gọi một ly cà phê sữa đá.",
        "Bạn có thể nói chậm hơn một chút được không?",
        "Cuối tuần này cả nhà mình về quê thăm ông bà.",
        "Ngày mai tôi phải đi làm sớm.",
        "Món phở ở quán này rất ngon.",
    ],
}
VOICES = {"en": "en-us", "vi": "vi"}


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..100); fine for the handful of runs a latency test makes."""
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(q / 100 * len(ordered)) - 1))]


def speak(language: str, folder: Path) -> list[np.ndarray]:
    """The test sentences as 16 kHz audio, spoken by espeak-ng."""
    from faster_whisper import decode_audio

    exe = shutil.which("espeak-ng") or shutil.which("espeak")
    if exe is None:
        sys.exit("The latency test speaks its own audio with espeak-ng: brew install espeak-ng / apt install espeak-ng.")
    clips = []
    for i, text in enumerate(SENTENCES[language]):
        path = folder / f"seed_{language}_{i}.wav"
        subprocess.run([exe, "-v", VOICES[language], "-s", "150", "-w", str(path), text], check=True)
        clips.append(decode_audio(str(path), sampling_rate=SAMPLE_RATE))
    return clips


def make_clip(seeds: list[np.ndarray], seconds: float, gap: float = 0.3) -> np.ndarray:
    """Join speech clips (with short pauses) until `seconds` long, then cut to exactly that length."""
    pause = np.zeros(int(gap * SAMPLE_RATE), dtype=np.float32)
    parts, length, i = [], 0, 0
    while length < seconds * SAMPLE_RATE:
        parts += [seeds[i % len(seeds)], pause]
        length += len(seeds[i % len(seeds)]) + len(pause)
        i += 1
    return np.concatenate(parts)[: int(seconds * SAMPLE_RATE)]


def write_wav(path: Path, audio: np.ndarray) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SAMPLE_RATE)
        w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())


def gpu() -> tuple[str, int | None]:
    """GPU name and MB in use right now, or ("cpu", None) without nvidia-smi."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.used", "--format=csv,noheader,nounits", "-i", "0"],
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        name, used = out.rsplit(",", 1)
        return name.strip(), int(used)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return "cpu", None


def languages_for(name: str, spec: str) -> list[str]:
    """English-only models get English, PhoWhisper gets Vietnamese, the rest get both."""
    model = (backends.parse(spec)[1] or "").lower()
    if model.endswith(".en"):
        return ["en"]
    if "phowhisper" in model or "phowhisper" in name:
        return ["vi"]
    return ["en", "vi"]


def resolve(names: list[str] | None) -> list[tuple[str, str]]:
    """Engine names from COMPARE_ENGINES, or raw specs such as whisper:small. Default: every ready one."""
    known = dict(settings.compare_engines)
    if not names:
        picked = list(settings.compare_engines)
    else:
        picked = [(n, known[n.lower()]) if n.lower() in known else (n, n) for n in names]
    ready = []
    for name, spec in picked:
        model = backends.parse(spec)[1] or ""
        if model.startswith(("/", ".", "models/")) and not (Path(model) / "model.bin").exists():
            print(f"skip {name}: {model} is not there (scripts/convert_phowhisper.sh)", flush=True)
            continue
        ready.append((name, spec))
    return ready


def parse_budget(items: list[str] | None) -> dict[float, float]:
    """["5=1.0", "10=1.5"] -> {5.0: 1.0, 10.0: 1.5}."""
    out = {}
    for item in items or []:
        length, _, limit = item.partition("=")
        out[float(length)] = float(limit)
    return out


def timed(path: str, language: str, spec: str) -> tuple[float, str]:
    """Seconds taken, and the transcript: a model stuck repeating itself shows up as a long, slow transcript."""
    t0 = time.perf_counter()
    text = transcribe_file(path, language, spec).text
    return time.perf_counter() - t0, text


def run(engines, durations, repeats, concurrency, folder: Path):
    seeds = {lang: speak(lang, folder) for lang in {lang for name, spec in engines for lang in languages_for(name, spec)}}
    clips = {}
    for lang, s in seeds.items():
        for d in durations:
            path = folder / f"{lang}_{d:g}s.wav"
            write_wav(path, make_clip(s, d))
            clips[lang, d] = str(path)

    runs, cold, warm, conc = [], [], [], []
    for name, spec in engines:
        langs = languages_for(name, spec)
        _, before = gpu()
        t0 = time.perf_counter()
        backends.get(spec).load()
        load_s = time.perf_counter() - t0
        _, after = gpu()
        first_s, _ = timed(clips[langs[0], durations[0]], langs[0], spec)
        mem = f"{after - before}" if before is not None and after is not None else "-"
        cold.append([name, spec, f"{load_s:.1f}", f"{first_s:.2f}", f"{load_s + first_s:.1f}", mem])
        print(f"[{name}] load {load_s:.1f}s, first decode {first_s:.2f}s", flush=True)

        for lang in langs:
            for d in durations:
                results = [timed(clips[lang, d], lang, spec) for _ in range(repeats)]
                secs = [s for s, _ in results]
                runs += [{"engine": name, "language": lang, "audio_s": d, "concurrent": 1, "seconds": round(s, 3), "chars": len(t), "text": t}
                         for s, t in results]
                warm.append([name, lang, f"{d:g}", repeats, f"{percentile(secs, 50):.2f}", f"{percentile(secs, 90):.2f}",
                             f"{max(secs):.2f}", f"{statistics.mean(secs) / d:.3f}"])
                print(f"  {lang} {d:g}s: p50 {percentile(secs, 50):.2f}s  p90 {percentile(secs, 90):.2f}s", flush=True)

        d = 5 if 5 in durations else durations[0]
        for n in concurrency:
            if n < 2:
                continue
            secs, wall = [], 0.0
            for _ in range(repeats):
                t0 = time.perf_counter()
                with ThreadPoolExecutor(n) as pool:  # n requests arrive at once
                    secs += [s for s, _ in pool.map(lambda _: timed(clips[langs[0], d], langs[0], spec), range(n))]
                wall += time.perf_counter() - t0
            runs += [{"engine": name, "language": langs[0], "audio_s": d, "concurrent": n, "seconds": round(s, 3)} for s in secs]
            conc.append([name, f"{d:g}", n, f"{percentile(secs, 50):.2f}", f"{percentile(secs, 90):.2f}",
                         f"{max(secs):.2f}", f"{len(secs) * d / wall:.1f}x"])
            print(f"  {n} at once: p90 {percentile(secs, 90):.2f}s", flush=True)
        release(spec)
    return runs, cold, warm, conc


def main() -> None:
    p = argparse.ArgumentParser(description="Measure STT latency per engine, clip length and load")
    p.add_argument("-e", "--engine", action="append", help="a COMPARE_ENGINES name (turbo) or a spec (whisper:small); repeatable")
    p.add_argument("--durations", type=float, nargs="+", default=[2, 5, 10, 20, 30], help="clip lengths in seconds")
    p.add_argument("--repeats", type=int, default=5, help="runs per clip length")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 4], help="requests arriving together")
    p.add_argument("--budget", action="append", help="LEN=SECONDS: fail if warm p90 for LEN-second clips is above SECONDS")
    p.add_argument("--out", type=Path, default=Path("bench-results/latency"))
    a = p.parse_args()

    engines = resolve(a.engine)
    if not engines:
        p.error("no engine to test")
    budget = parse_budget(a.budget)
    a.out.mkdir(parents=True, exist_ok=True)
    gpu_name, _ = gpu()
    with tempfile.TemporaryDirectory() as tmp:
        runs, cold, warm, conc = run(engines, sorted(a.durations), a.repeats, a.concurrency, Path(tmp))

    checks, failed = [], False
    for name, lang, d, _, p50, p90, *_ in warm:
        limit = budget.get(float(d))
        if limit is not None:
            ok = float(p90) <= limit
            failed |= not ok
            checks.append([name, lang, d, p90, f"{limit:g}", "PASS" if ok else "FAIL"])

    report = [
        f"# Latency on {gpu_name}",
        f"Whisper: device {settings.device}, compute {settings.compute_type}, beam {settings.beam_size}. "
        f"{a.repeats} runs per row. One decode at a time (requests queue).",
        "\n## Cold start\n",
        table(["engine", "spec", "load s", "first decode s", "total s", "GPU MB"], cold),
        "\n## Warm latency\n",
        table(["engine", "language", "audio s", "runs", "p50 s", "p90 s", "max s", "RTF"], warm),
        "\nRTF = seconds spent / seconds of audio; 0.1 means a 10 s clip takes 1 s.",
    ]
    if conc:
        report += ["\n## Several requests at once\n",
                   table(["engine", "audio s", "at once", "p50 s", "p90 s", "max s", "throughput"], conc),
                   "\nEach request's time includes waiting for the ones ahead of it. Throughput = audio seconds handled per second."]
    if checks:
        report += ["\n## Budget\n", table(["engine", "language", "audio s", "p90 s", "limit s", "result"], checks)]
    text = "\n".join(report) + "\n"
    write_csv(a.out / "runs.csv", runs)
    (a.out / "latency.md").write_text(text, encoding="utf-8")
    print("\n" + text)
    print(f"Details: {a.out / 'runs.csv'}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
