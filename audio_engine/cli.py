"""Try the engine from the terminal:

    uv run python -m audio_engine.cli speech.wav
    uv run python -m audio_engine.cli speech.wav --target "I would like a cup of coffee, please."
"""

import argparse
import json

from .assess import assess
from .transcribe import transcribe_file


def main() -> None:
    p = argparse.ArgumentParser(description="Transcribe (and optionally assess) an English audio file")
    p.add_argument("audio")
    p.add_argument("--target", help="the sentence the speaker was reading; enables the assessment")
    args = p.parse_args()
    t = transcribe_file(args.audio)
    print(json.dumps(assess(args.target, t) if args.target else t.to_dict(), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
