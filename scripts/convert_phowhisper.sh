#!/usr/bin/env bash
# Convert VinAI's PhoWhisper (Vietnamese Whisper) to CTranslate2 so the Whisper engine can run it.
# Needs transformers and torch:  uv sync --extra phoneme  (or --extra qwen)
#   scripts/convert_phowhisper.sh            # medium -> models/phowhisper-medium
#   scripts/convert_phowhisper.sh large      # large  -> models/phowhisper-large
set -euo pipefail
size="${1:-medium}"
uv run ct2-transformers-converter --model "vinai/PhoWhisper-${size}" --output_dir "models/phowhisper-${size}" \
  --quantization int8 --copy_files tokenizer.json preprocessor_config.json --force
echo "Done: models/phowhisper-${size}"
