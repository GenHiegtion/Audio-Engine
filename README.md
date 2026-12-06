# Audio Engine

Speech-to-text for the Talkwise English-learning app. The default engine is Whisper through [faster-whisper](https://github.com/SYSTRAN/faster-whisper), which runs locally on CPU and needs no API key. [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) can take over Vietnamese and mixed speech, and an optional phoneme check catches mispronunciations that Whisper lets through.

Two things it does:

- **`POST /stt`**: audio in, transcript out, with per-word timings and Whisper's confidence for each word.
- **`POST /assess?target=...`**: the learner reads a sentence, and the engine returns a score and per-word feedback (wrong, missing or unclear words, and with the phoneme check, wrong sounds).

## Run

```bash
uv sync
uv run uvicorn audio_engine.main:app --port 8020     # docs at http://localhost:8020/docs
uv run pytest                                          # tests fake the model, so they are fast
```

Optional extras (they pull in PyTorch, so they are not installed by default):

```bash
uv sync --extra qwen          # Qwen3-ASR engine
uv sync --extra phoneme       # phoneme check for /assess; also: brew install espeak-ng (apt install espeak-ng on Linux)
```

The first request downloads the model (`base.en`, about 150 MB) into the Hugging Face cache. Change it with `WHISPER_MODEL` (see `env.example`).

**Test page:** open http://localhost:8020/ to record from the microphone or upload a file, optionally type the sentence you are reading, and press Analyse. It shows the score, the sentence with wrong words marked, and a table of word timings with confidence.

Try it from the terminal:

```bash
uv run python -m audio_engine.cli speech.wav
uv run python -m audio_engine.cli speech.wav --target "I would like a cup of coffee, please."
```

## API

Send audio either as a raw body (what a browser `MediaRecorder` blob sends) or as a multipart `file` field. Formats: wav, mp3, m4a, ogg, webm/opus, flac. Limit: 25 MB.

```bash
# raw body, e.g. a recording from the browser
curl -X POST --data-binary @speech.webm -H "Content-Type: audio/webm" \
  "http://localhost:8020/assess?target=I%20would%20like%20a%20cup%20of%20coffee%2C%20please."

# multipart
curl -X POST -F "file=@speech.wav" http://localhost:8020/stt
```

### Languages

`/stt` takes an optional `language` query parameter: `en` (default), `vi` or another ISO code, or `auto` to let Whisper detect it. `/assess` is always English, because it compares against an English target sentence.

```bash
curl -X POST --data-binary @tieng-viet.wav -H "Content-Type: audio/wav" "http://localhost:8020/stt?language=vi"
```

Other languages need a **multilingual** engine. The default `base.en` is English-only and answers `422` with a hint. Start the server with `WHISPER_MODEL=small` (about 480 MB) or larger, or route Vietnamese to Qwen3-ASR (see [Engines](#engines)):

```bash
WHISPER_MODEL=small uv run uvicorn audio_engine.main:app --port 8020
```

With `auto`, the response includes the detected `language` and `language_probability`. `GET /health` reports `"multilingual": true/false`. Vietnamese is less accurate than English. Tones and letters like "đ" are sometimes wrong (a sample "sữa đá" came back as "sữa ná" with `small`), so use `medium` or `large-v3` when quality matters. Forcing `en` on Vietnamese speech returns Vietnamese text labelled English, so use `auto` if you do not know what the learner will say.

`/stt` returns:

```json
{"text": "I would like a cup of coffee, please.", "language": "en", "duration": 2.21,
 "language_probability": 1.0,
 "words": [{"word": "I", "start": 0.0, "end": 0.12, "probability": 0.906}]}
```

`/assess` returns:

```json
{"score": 75, "summary": "Good effort. Work on the highlighted words.",
 "transcript": "I would like a cup of toffee.",
 "words": [{"word": "coffee,", "ok": false, "tip": "Heard \"toffee\". Try \"coffee\" again, slowly."}],
 "extra": [], "heard_words": [{"word": "I", "start": 0.0, "end": 0.12, "probability": 0.906}]}
```

`words` keeps the target sentence's own spelling and order. `extra` lists words the learner said that were not in the target. `heard_words` is what Whisper heard, with timings and confidence. Errors: `400` no audio, `413` too large, `422` unreadable audio or missing `target`.

## Streaming (live transcription)

`WS /stt/stream?language=en|vi|auto[&engine=<name from GET /engines>]` turns speech into text while the person is still talking:

1. Send binary frames of 16 kHz, mono, 16-bit little-endian PCM (100–250 ms each), then the text frame `{"type":"end"}`.
2. Receive `ready`, then `partial` events (`committed` text will not change any more, `pending` may) and one `final` per sentence, which replaces that sentence's partials. `done` follows `end`; `error` explains problems.

The server decodes the current sentence again every 0.5 s and commits the words two decodes agree on; after 0.6 s of silence (Silero VAD) it decodes the sentence once more with the full beam and sends the `final`. Settings: `STREAM_ROUTES`, `STREAM_BEAM_SIZE`, `STREAM_STEP_SEC`, `STREAM_ENDPOINT_SEC`, `STREAM_MAX_UTTERANCE_SEC`, `STREAM_MAX_SESSIONS`. Only Whisper engines stream. The test page's **🔴 Live** button streams the microphone to every ticked engine side by side; `scripts/stream_client.py` streams a file and measures latency.

On a T4 (one stream): first text after about 1 s, and the `final` arrives 1–1.5 s after the speaker stops (including the 0.6 s pause it waits for). Three engines streaming at once share the GPU, so their finals take 3–6 s.

## API key and LLM

Set `API_KEY` to require a key on `/stt`, `/assess`, `/chat` and `/stt/stream`: header `X-API-Key`, `Authorization: Bearer …`, or `?key=` (browsers cannot set headers on a WebSocket, so the test pages read `?key=` from their own URL). `/health` and the pages stay open.

`POST /chat` sends a transcript to Gemini with a system prompt: `{"message", "history": [{"role": "user"|"model", "text"}], "system"}` → `{"reply", "model", "seconds"}`. It needs `GEMINI_API_KEY` (never returned to clients); `GEMINI_MODEL` and `LLM_SYSTEM_PROMPT` change the model and the default prompt, and the test page can edit the prompt per message.

## Modal ops console

[modal_console.py](modal_console.py) deploys a small CPU app next to the GPU app from [modal_app.py](modal_app.py). It is a password-protected page that keeps the T4 warm for a chosen time and turns it off when that time ends, even with the page closed: a schedule checks every 5 minutes. It also shows the containers running now, requests and cold starts over 1 h, 24 h or 7 days, the billed cost of this month, and a log of who did what. It changes the GPU app's autoscaler at runtime and never redeploys it, so the next `modal deploy modal_app.py` restores the values in that file.

```bash
cp .env.console.example .env.console      # set CONSOLE_PASSWORD (12+ characters) and AUDIO_ENGINE_URL
modal secret create audio-engine-console --from-dotenv .env.console --force
modal deploy modal_console.py            # prints the console URL
```

The console starts at most one GPU, because `modal_app.py` runs one container on purpose. Set `MAX_GPUS` (up to 3) in the secret to allow more. Each `/stt/stream` session counts as a single request that lasts the whole session, so streams pull up the "Request time" figure. The code is in [audio_console/](audio_console/) and needs no Modal SDK to test (`uv run pytest tests/console`).

## Colab

[colab/api_server.ipynb](colab/api_server.ipynb) runs the API with streaming on a free T4 behind a public Cloudflare URL, with a generated API key and the Gemini key from Colab Secrets. The notebook carries the code itself; after changing the code, rebuild it with `python scripts/build_colab_notebook.py` and upload it again.

## Engines

An engine is named `whisper` or `qwen3`, optionally with a model: `whisper:large-v3-turbo`, `qwen3:Qwen/Qwen3-ASR-1.7B`, or `whisper:/path/to/folder` for a local model. `STT_BACKEND` sets the default for `/stt`, and `STT_ROUTES` picks a different one per language:

```bash
# Whisper for English, Qwen3-ASR for Vietnamese and auto-detect
STT_ROUTES=vi=qwen3,auto=qwen3 uv run uvicorn audio_engine.main:app --port 8020
```

`/assess` always uses `ASSESS_BACKEND` (Whisper by default), because its scoring uses Whisper's per-word confidence. `GET /health` shows which engine serves each language.

| Engine | Good at | Watch out for |
|---|---|---|
| Whisper `base.en` / `small` | English on CPU, per-word confidence | Vietnamese tones; one language per clip |
| Whisper `large-v3-turbo` | Accuracy close to `large-v3` at several times the speed | Wants a GPU for real-time use |
| PhoWhisper (VinAI) | Vietnamese only, fine-tuned on Vietnamese | Must be converted to CTranslate2 first (below); no English |
| Qwen3-ASR 0.6B / 1.7B | Vietnamese, mixed Vietnamese–English, language ID | No per-word confidence; word timings need `QWEN_ALIGNER`; int4 builds lose Vietnamese accuracy; wants a GPU |

To run PhoWhisper through the Whisper engine, convert it once (needs `transformers` and `torch`), then point an engine at the folder:

```bash
ct2-transformers-converter --model vinai/PhoWhisper-medium --output_dir models/phowhisper-medium \
  --quantization int8 --copy_files tokenizer.json preprocessor_config.json
STT_ROUTES=vi=whisper:models/phowhisper-medium uv run uvicorn audio_engine.main:app --port 8020
```

### Compare page

http://localhost:8020/compare takes one recording (or file) and runs it through several engines side by side, with each one's time, detected language, transcript and word confidence. Type what you really said to get a WER per engine. The engines are the ones in `COMPARE_ENGINES` (default: `large-v3-turbo`, `medium.en` and PhoWhisper-medium); `/stt?engine=<name>` accepts only those names, so callers cannot make the server load other models. PhoWhisper needs converting once:

```bash
uv sync --extra phoneme              # transformers + torch, for the converter
scripts/convert_phowhisper.sh        # -> models/phowhisper-medium
```

There is no `large-v3-turbo.en`: Whisper's English-only models stop at `medium.en`. To see the turbo model in English-only mode, pick `en` as the language.

**Same comparison on a Kaggle GPU, in Gradio:** [kaggle/compare_ui.ipynb](kaggle/compare_ui.ipynb) installs the `ui` extra, converts PhoWhisper and runs `python -m audio_engine.gradio_app --share --preload`, which prints a public `https://….gradio.live` link. Anyone with the link can use it while the notebook runs; set `UI_PASSWORD` if you need a login (user `talkwise`). On a T4 each clip takes about a second instead of tens of seconds on a laptop CPU.

## Benchmark

Pick engines on numbers from your own audio, not public leaderboards. `audio_engine.bench` runs engines over a manifest and reports WER, CER, speed (RTF and latency) and language-ID accuracy per language and category:

```bash
python scripts/make_smoke_set.py   # macOS: synthetic clips in eval/smoke, to check that everything runs
uv run python -m audio_engine.bench eval/smoke/manifest.csv -b whisper:small -b whisper:large-v3-turbo
uv run python -m audio_engine.bench eval/smoke/manifest.csv --language auto -b whisper:small   # test language detection
uv run python -m audio_engine.bench eval/smoke/assess.csv --assess --phonemes                   # pronunciation check
```

`manifest.csv` has the columns `audio,language,text,category`. `audio` is a path relative to the manifest, `language` is `en`, `vi` or `mix`, `text` is what was really said (write numbers as words), and `category` groups results (for example `read`, `free`, `accented`). `assess.csv` has `audio,target,wrong`, where `wrong` lists the target words that were mispronounced. Results go to `bench-results/` (`summary.md`, `per_clip.csv`).

The synthetic set only proves the pipeline works; machine voices are far cleaner than learners. Before choosing, collect 200–300 real clips: Vietnamese learners reading and speaking English, Vietnamese speech, and mixed speech.

**On a GPU (Kaggle):** [kaggle/benchmark.ipynb](kaggle/benchmark.ipynb) installs everything, converts PhoWhisper and runs all the comparisons on a free T4. The notebook explains the setup (GitHub token secret or uploaded code, plus the audio as a Kaggle Dataset).

## Test API on a Kaggle GPU

[kaggle/api_server.ipynb](kaggle/api_server.ipynb) runs this FastAPI app on a T4 (`WHISPER_MODEL=large-v3-turbo`, models preloaded with `PRELOAD=1`) and opens a public `https://….trycloudflare.com` URL through a Cloudflare Quick Tunnel, so the Talkwise frontend or `curl` can call `/stt` and `/assess` exactly as they would locally. It checks itself through the public URL, then keeps the server alive until you stop the last cell. The URL changes every run and has no login, so use it for testing only.

## Latency

`audio_engine.latency` times each engine on the machine it runs on, with no recordings needed: it speaks test sentences with espeak-ng (English and Vietnamese), joins them into 2, 5, 10, 20 and 30 second clips, and reports cold start (load + first decode), warm p50/p90/max and RTF per clip length and language, latency when several requests arrive together (they queue, since one decode runs at a time), and GPU memory per model.

```bash
uv run python -m audio_engine.latency                                    # every ready engine in COMPARE_ENGINES
uv run python -m audio_engine.latency -e turbo --budget 5=1.0 --budget 10=1.5
```

`--budget 5=1.0` fails the run (exit code 1) when warm p90 for 5-second clips is above 1 second, so it can gate a deploy. Results go to `bench-results/latency/` (`latency.md`, and `runs.csv` with every run's transcript, since a model that loops or falls back to higher temperatures shows up as a slow run). [kaggle/compare_ui.ipynb](kaggle/compare_ui.ipynb) runs it on the T4 before opening the Gradio page.

The main latency knobs are the model, `WHISPER_COMPUTE_TYPE` (`float16` or `int8_float16` on a GPU) and `WHISPER_BEAM_SIZE` (5 by default; 1 is greedy and faster).

## Phoneme check

Whisper tends to hear the word the learner meant, so "think" said as "sink" passes a word-level check. With `PHONEME_SCORING=1`, `/assess` also:

1. turns each target word into its expected phonemes with espeak-ng (American English),
2. runs a wav2vec2 phoneme recogniser (`facebook/wav2vec2-lv-60-espeak-cv-ft`, about 1.2 GB) that writes down the sounds it hears without knowing the target,
3. aligns the two and scores each word by the share of its sounds that were right.

Each word then has `"phonemes": {"expected": "θɪŋk", "heard": "sɪŋk", "score": 75}`. A word Whisper accepted but whose sounds score under 75 is flagged with a tip such as `Sounds like /s/ instead of /θ/.`, and the overall score becomes half the word score and half the sound score. Close vowels count as the same sound, since recognisers confuse them even for native speakers. The threshold and the vowel groups in `audio_engine/phonemes.py` are first guesses: calibrate them with `bench --assess --phonemes` on real recordings.

## How it fits Talkwise

The Talkwise frontend recorded audio in the browser and posted it as a raw body. Point it at this service's `/assess` to get the result shown on the pronunciation screen. The response shape (`score`, `words[{word, ok, tip}]`, `summary`, `transcript`) is the one the frontend expects.

## How scoring works

The transcript is aligned with the target sentence word by word. A matching word earns credit scaled by Whisper's confidence; a word under 0.45 confidence counts as unclear. Wrong words report what was heard, and missing words are called out.

## Limits

- Without the phoneme check, `/assess` is a text-level check, and Whisper tends to auto-correct a mispronounced word into the right one. The phoneme check closes much of that gap, but it is a simple aligner, not a trained scoring model; if its numbers on real learners are not good enough, a dedicated service such as Azure Pronunciation Assessment is the next step.
- `PyAV` is pinned below 16 because newer versions break faster-whisper's audio decoding.
- One request is decoded at a time. For many users, run several workers or move to a GPU. Kaggle is for benchmarking, not serving: sessions end after 12 hours and have no fixed address.
