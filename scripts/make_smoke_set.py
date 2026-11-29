"""Build a small synthetic test set with macOS `say`, to check the benchmark runs end to end.

    python scripts/make_smoke_set.py            # writes eval/smoke/{manifest.csv, assess.csv, *.wav}

Machine voices are much cleaner than learners, so the numbers only show that the pipeline works and how engines
rank on easy audio. Real decisions need real learner recordings in the same manifest format (see README).
The Vietnamese voice reading English stands in for Vietnamese-accented English.
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

ENGLISH = [
    "I would like a cup of coffee please",
    "Could you tell me the way to the train station",
    "She usually goes to the gym after work",
    "We are going to visit our grandparents this weekend",
    "The weather is getting colder every day",
    "I think this is the best book I have ever read",
    "Can I pay by credit card",
    "He has been learning English for three years",
]
VIETNAMESE = [
    "Hôm nay trời đẹp quá, mình đi dạo nhé",
    "Tôi muốn gọi một ly cà phê sữa đá",
    "Bạn có thể nói chậm hơn một chút được không",
    "Ngày mai tôi phải đi làm sớm",
    "Cuối tuần này cả nhà mình về quê thăm ông bà",
    "Món phở ở quán này rất ngon",
]
MIXED = [
    "Hôm nay mình có meeting với team lúc ba giờ",
    "Bạn gửi cho mình cái file report nhé",
    "Mình đang học English để đi interview",
    "Cái deadline này gấp quá, mình cần thêm time",
]
# (target, what the voice actually says, target words said wrong). The swaps are the classic ones for Vietnamese
# learners: th -> s / t, dropped final consonants, sh -> s.
ASSESS = [
    ("I think it is three o'clock", "I sink it is tree o'clock", "think three"),
    ("They thought about the weather", "Dey taught about de wedder", "they thought the weather"),
    ("She sells fish at the market", "See sells fit at the market", "she fish"),
    ("I like this black cat", "I lie this black ca", "like cat"),
    ("Please wash the dishes", "Please was the dishes", "wash"),
    ("Can I have some water", "Can I have some water", ""),
    ("We went to the beach yesterday", "We went to the beach yesterday", ""),
    ("My brother works in a bank", "My brother works in a bank", ""),
]


def say(text: str, voice: str, out: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        aiff = Path(tmp) / "x.aiff"
        subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(out)], check=True)


def main() -> None:
    if sys.platform != "darwin":
        sys.exit("This script uses macOS `say`. On other systems, record or collect clips and write the manifest by hand.")
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "eval/smoke")
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    jobs = [(f"en_{v.lower()}_{i}", t, v, "en", "read") for v in ("Samantha", "Daniel") for i, t in enumerate(ENGLISH)]
    jobs += [(f"en_accented_{i}", t, "Linh", "en", "accented") for i, t in enumerate(ENGLISH)]
    jobs += [(f"vi_{i}", t, "Linh", "vi", "read") for i, t in enumerate(VIETNAMESE)]
    jobs += [(f"mix_{i}", t, "Linh", "mix", "code-switch") for i, t in enumerate(MIXED)]
    for name, text, voice, lang, cat in jobs:
        say(text, voice, out / f"{name}.wav")
        rows.append({"audio": f"{name}.wav", "language": lang, "text": text, "category": cat})
        print(name, flush=True)
    with (out / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "language", "text", "category"])
        w.writeheader()
        w.writerows(rows)

    rows = []
    for i, (target, spoken, wrong) in enumerate(ASSESS):
        name = f"assess_{i}.wav"
        say(spoken, "Samantha", out / name)
        rows.append({"audio": name, "target": target, "wrong": wrong})
    with (out / "assess.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["audio", "target", "wrong"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {out}/manifest.csv and {out}/assess.csv")


if __name__ == "__main__":
    main()
