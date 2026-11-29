"""Build colab/api_server.ipynb from the code in this repo.

The notebook carries the code itself (one %%writefile cell per file), so it runs on Colab without Drive, GitHub
tokens or uploads, and a SHA-256 check cell proves the copy matches the repo. Run this after changing the code, then
in Colab: File -> Upload notebook (or open the file from Drive).

    python scripts/build_colab_notebook.py
"""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "colab" / "api_server.ipynb"

# Everything the API needs on Colab. qwen3.py is left out (Qwen3-ASR is not used there) and only imported when asked for.
FILES = [
    "pyproject.toml",
    "audio_engine/config.py",
    "audio_engine/transcribe.py",
    "audio_engine/backends/__init__.py",
    "audio_engine/backends/whisper.py",
    "audio_engine/assess.py",
    "audio_engine/phonemes.py",
    "audio_engine/streaming.py",
    "audio_engine/llm.py",
    "audio_engine/main.py",
    "audio_engine/static/index.html",
    "audio_engine/static/compare.html",
    "scripts/stream_client.py",
]

INTRO = """# Audio Engine: STT API + streaming on a Colab GPU

Runs the Audio-Engine FastAPI app on a T4 and opens a public `https://….trycloudflare.com` URL (Cloudflare Quick Tunnel, no account):

- `POST /stt`, `POST /assess`: send a whole file, as before.
- `WS /stt/stream`: **streaming**, text appears while you speak (`partial`), each sentence is closed by a `final`.
- `POST /chat`: send a transcript to Gemini with a system prompt (needs the `GEMINI_API_KEY` secret).
- `/` test page (**🔴 Live** microphone button with all engines side by side, LLM panel), `/compare`, `/docs`.

**API key** (generated, printed by "Start the API"): send it as the `X-API-Key` header, `Authorization: Bearer …` or `?key=`.

**How to run:** *Runtime → Change runtime type → T4 GPU*, add the `GEMINI_API_KEY` secret (🔑) if you want the LLM, then *Run all*. The `%%writefile` cells write the Audio-Engine code to `/content/Audio-Engine` (generated from the repo by `scripts/build_colab_notebook.py` and checked by SHA-256). The URL changes on every run and dies with the runtime: for testing only."""

SETUP = """# Check the GPU and create the code folders
import os, subprocess
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv,noheader", shell=True, capture_output=True, text=True).stdout
      or "NO GPU: Runtime > Change runtime type > T4 GPU")
SRC = "/content/Audio-Engine"
for d in ("audio_engine/backends", "audio_engine/static", "scripts", "models"):
    os.makedirs(f"{SRC}/{d}", exist_ok=True)
open(f"{SRC}/audio_engine/__init__.py", "a").close()
os.chdir(SRC)
print(os.getcwd())"""

INSTALL = """# Check that the files written above match the repo (SHA-256), then install
import hashlib
LOCAL = __HASHES__
bad = [f for f, h in LOCAL.items() if hashlib.sha256(open(f"{SRC}/{f}", "rb").read().rstrip(b"\\n")).hexdigest()[:16] != h]
print("Code matches the repo" if not bad else f"⚠️ DIFFERENT from the repo: {bad}")

!pip install -q -e {SRC}
!apt-get -qq install -y espeak-ng > /dev/null
import faster_whisper, ctranslate2
print("faster-whisper", faster_whisper.__version__, "| ctranslate2", ctranslate2.__version__, "| CUDA devices:", ctranslate2.get_cuda_device_count())"""

SETTINGS = """# Server settings. faster-whisper (CTranslate2) needs cuDNN 9 / cuBLAS 12; on Colab they are pip packages outside the
# library path ("Could not load library libcudnn_ops.so.9"), so point LD_LIBRARY_PATH at them. This only affects
# processes started from here on (the server), not this notebook's own kernel.
import glob, site, secrets
libs = [d for sp in site.getsitepackages() for d in glob.glob(f"{sp}/nvidia/*/lib")]
os.environ["LD_LIBRARY_PATH"] = ":".join(libs + [os.environ.get("LD_LIBRARY_PATH", "")])

USE_PHOWHISPER = True   # Vietnamese goes to PhoWhisper-medium (converted below, ~3 min); False = turbo for Vietnamese too

KEY_FILE = "/content/api_key.txt"   # keep the same server key when this cell runs again
if not os.path.exists(KEY_FILE):
    open(KEY_FILE, "w").write(secrets.token_urlsafe(18))
API_KEY = open(KEY_FILE).read().strip()

os.environ.update(
    WHISPER_DEVICE="cuda",
    WHISPER_COMPUTE_TYPE="float16",
    WHISPER_MODEL="large-v3-turbo",          # /stt, /assess and streaming for English / auto
    # All three engines are preloaded (~2 GB of GPU each): /compare and Live "all engines side by side" use them
    COMPARE_ENGINES="turbo=whisper:large-v3-turbo,medium.en=whisper:medium.en" + (",phowhisper=whisper:models/phowhisper-medium" if USE_PHOWHISPER else ""),
    PRELOAD="1",                             # load the models at startup
    CORS_ORIGINS="*",                        # other systems may call from a browser on any domain
    API_KEY=API_KEY,
    STREAM_BEAM_SIZE="1",                    # partials: greedy, for speed; each sentence's final pass: beam 5
    STREAM_STEP_SEC="0.5",
    STREAM_ENDPOINT_SEC="0.6",               # silence that ends a sentence
    STREAM_MAX_SESSIONS="6",                 # Live with 3 engines side by side = 3 sessions
)
if USE_PHOWHISPER:
    os.environ["STT_ROUTES"] = "vi=whisper:models/phowhisper-medium"
    os.environ["STREAM_ROUTES"] = "vi=whisper:models/phowhisper-medium"

# ---- LLM (Gemini), to try the speak -> transcribe -> reply loop ----
# Key: click 🔑 (Secrets) in the left sidebar, add a secret named GEMINI_API_KEY and turn on "Notebook access".
# The key only lives in the server's environment: it is never printed or sent to the browser.
GEMINI_MODEL = "gemini-flash-lite-latest"   # default; ~1 s a reply. Full Flash took 25 s+ on the free tier (Nov 2026)
# Models the test page may pick from (others are refused). Fast and working with a free key in Nov 2026:
GEMINI_MODELS = "gemini-flash-lite-latest,gemini-3.5-flash-lite,gemini-3-flash-preview,gemini-3.6-flash,gemini-3.5-flash,gemini-flash-latest"
SYSTEM_PROMPT = ""   # empty = the default prompt (Talkwise, an English speaking partner); the test page can edit it too
try:
    from google.colab import userdata
    os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
    gemini = "set (from Colab Secrets)"
except Exception as e:  # no such secret yet, or the notebook has no access to it
    os.environ.pop("GEMINI_API_KEY", None)
    gemini = f"NOT SET ({type(e).__name__}): add the GEMINI_API_KEY secret, then run this cell and 'Start the API' again"
os.environ["GEMINI_MODEL"] = GEMINI_MODEL
os.environ["GEMINI_MODELS"] = GEMINI_MODELS
if SYSTEM_PROMPT.strip():
    os.environ["LLM_SYSTEM_PROMPT"] = SYSTEM_PROMPT
else:
    os.environ.pop("LLM_SYSTEM_PROMPT", None)

print("Server API key:", API_KEY)
print("Gemini key:", gemini, "| model:", GEMINI_MODEL)"""

PHOWHISPER = """# PhoWhisper-medium (VinAI) -> CTranslate2 float16, once per runtime
from pathlib import Path
if USE_PHOWHISPER and not Path("models/phowhisper-medium/model.bin").exists():
    !ct2-transformers-converter --model vinai/PhoWhisper-medium --output_dir models/phowhisper-medium --quantization float16 --copy_files tokenizer.json preprocessor_config.json
print("PhoWhisper:", "ready" if Path("models/phowhisper-medium/model.bin").exists() else "skipped")"""

START_MD = """## Start the API
Starts the server (models load in about a minute), opens the tunnel and prints the URL and API key. Server and tunnel run in the background."""

START = """# Start the API: the server (models load in ~30-60 s), then a Cloudflare tunnel with a public URL.
# Both run in the background; this cell does not need to keep running.
import re, subprocess, time, urllib.request

def alive(url="http://localhost:8020/health"):
    try:
        return urllib.request.urlopen(url, timeout=3).status == 200
    except Exception:
        return False

RESTART = True   # True: stop the old server (to pick up new code/settings); False: keep it if it is running
if RESTART:
    subprocess.run("pkill -f 'uvicorn audio_engine.main:app'", shell=True)
    time.sleep(2)
if not alive():
    server = subprocess.Popen(
        ["python", "-m", "uvicorn", "audio_engine.main:app", "--host", "0.0.0.0", "--port", "8020", "--ws-ping-interval", "20"],
        cwd=SRC, stdout=open(f"{SRC}/server.log", "w"), stderr=subprocess.STDOUT,
    )
    t0 = time.time()
    while not alive():
        if server.poll() is not None:
            print(open(f"{SRC}/server.log").read()[-3000:])
            raise RuntimeError("The server stopped while starting; see the log above.")
        time.sleep(2)
    print(f"Server ready after {time.time() - t0:.0f} s")

if not os.path.exists("/content/cloudflared"):
    urllib.request.urlretrieve("https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "/content/cloudflared")
    os.chmod("/content/cloudflared", 0o755)
URL = None
m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open("/content/tunnel.log").read()) if os.path.exists("/content/tunnel.log") else None
if m and subprocess.run("pgrep -f 'cloudflared tunnel'", shell=True, capture_output=True).returncode == 0:
    URL = m.group(0)   # the tunnel is still running: keep its URL
else:
    tunnel = subprocess.Popen(["/content/cloudflared", "tunnel", "--url", "http://localhost:8020", "--no-autoupdate"],
                              stdout=open("/content/tunnel.log", "w"), stderr=subprocess.STDOUT)
    for _ in range(60):
        m = re.search(r"https://[a-z0-9-]+\\.trycloudflare\\.com", open("/content/tunnel.log").read())
        if m:
            URL = m.group(0)
            break
        time.sleep(1)
if URL is None:
    print(open("/content/tunnel.log").read()[-2000:])
    raise RuntimeError("Could not get a tunnel URL; see the log above.")
WS_URL = URL.replace("https://", "wss://")

print(f'''
API:            {URL}
Streaming (WS): {WS_URL}/stt/stream?language=en
API key:        {API_KEY}

Test page (Live button, LLM):  {URL}/?key={API_KEY}
Compare engines:               {URL}/compare?key={API_KEY}
Docs:                          {URL}/docs
Health:                        {URL}/health
''')"""

SELF_TEST = """# Self-test through the public URL: build multi-sentence speech with pauses (espeak-ng) and stream it in real time.
import json, wave, numpy as np
from faster_whisper import decode_audio

def speech_file(path, voice, sentences, pause=1.0):
    parts = []
    for i, s in enumerate(sentences):
        subprocess.run(["espeak-ng", "-v", voice, "-s", "150", "-w", f"/tmp/s{i}.wav", s], check=True)
        parts += [decode_audio(f"/tmp/s{i}.wav", sampling_rate=16000), np.zeros(int(pause * 16000), np.float32)]
    x = (np.concatenate(parts) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000); w.writeframes(x.tobytes())
    return len(x) / 16000

print("en:", speech_file("/tmp/en.wav", "en-us", ["I would like a cup of coffee, please.", "The weather is particularly lovely this Thursday.",
                                                     "Could you tell me the way to the train station?"]), "s")
print("vi:", speech_file("/tmp/vi.wav", "vi", ["Tôi muốn gọi một ly cà phê sữa đá.", "Hôm nay trời đẹp quá, chúng ta đi dạo nhé."]), "s")

# 1) API key: no key -> 401
r = subprocess.run(["curl", "-s", "-o", "/dev/null", "-w", "%{http_code}", "-X", "POST", "--data-binary", "@/tmp/en.wav",
                    "-H", "Content-Type: audio/wav", f"{URL}/stt"], capture_output=True, text=True)
print("POST /stt without a key ->", r.stdout)

# 2) streaming over wss (a new tunnel's DNS sometimes needs a few seconds)
for lang in ("en", "vi"):
    print(f"\\n===== stream {lang} =====")
    for attempt in range(6):
        p = subprocess.run(["python", f"{SRC}/scripts/stream_client.py", f"/tmp/{lang}.wav", "--url", WS_URL, "--key", API_KEY, "--language", lang],
                           capture_output=True, text=True)
        if p.returncode == 0:
            break
        print("could not connect yet, retrying:", p.stderr.strip().splitlines()[-1:]); time.sleep(5)
    print(p.stdout[-4000:] or p.stderr[-2000:])

# 3) LLM: one message through /chat (needs the GEMINI_API_KEY secret)
req = urllib.request.Request(f"{URL}/chat", data=json.dumps({"message": "I want to drink coffee yesterday."}).encode(),
                             headers={"Content-Type": "application/json", "X-API-Key": API_KEY})
try:
    print("\\n===== LLM =====\\n", json.load(urllib.request.urlopen(req, timeout=60)))
except urllib.error.HTTPError as e:
    print("\\n===== LLM =====\\n", e.code, json.load(e).get("detail"))"""

PARALLEL = """# All three engines streaming at once (like Live "all engines side by side"): can one T4 keep up in real time?
import urllib.request, json, concurrent.futures as cf
print([e["id"] + (" ✓" if e["ready"] else " ✗") for e in json.load(urllib.request.urlopen(f"{URL}/engines"))])
print("GPU:", subprocess.run("nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader", shell=True, capture_output=True, text=True).stdout)

def stream(engine, lang, wav):
    p = subprocess.run(["python", f"{SRC}/scripts/stream_client.py", wav, "--url", WS_URL, "--key", API_KEY, "--language", lang, "--engine", engine],
                       capture_output=True, text=True)
    return engine, p.stdout[-2500:] or p.stderr[-1500:]

with cf.ThreadPoolExecutor(3) as ex:
    for engine, out in ex.map(lambda a: stream(*a), [("turbo", "en", "/tmp/en.wav"), ("medium.en", "en", "/tmp/en.wav"), ("phowhisper", "vi", "/tmp/vi.wav")]):
        print(f"\\n===== {engine} =====\\n{out}")"""

LLM_CHECK = """# LLM check through the public URL: default model, a picked model (with history), and a model that is not allowed
import urllib.request, json

def chat(message, history=(), model=None):
    req = urllib.request.Request(f"{URL}/chat", data=json.dumps({"message": message, "history": list(history), "model": model}).encode(),
                                 headers={"Content-Type": "application/json", "X-API-Key": API_KEY})
    try:
        return json.load(urllib.request.urlopen(req, timeout=60))
    except urllib.error.HTTPError as err:
        return {"error": err.code, "detail": json.load(err).get("detail")}

print(json.load(urllib.request.urlopen(f"{URL}/chat/config"))["models"])
first = chat("yesterday i go to the market and buy many fruit")
print(first)
print(chat("i buy mango and banana", [{"role": "user", "text": "yesterday i go to the market and buy many fruit"},
                                      {"role": "model", "text": first.get("reply", "")}], model="gemini-3.5-flash-lite"))
print(chat("hello", model="gemini-ultra"))"""

USAGE = """## How other systems call it

**Whole file (as before)**, with the key:
```bash
curl -X POST --data-binary @speech.webm -H "Content-Type: audio/webm" -H "X-API-Key: $KEY" "https://….trycloudflare.com/stt?language=auto"
```

**Streaming** `wss://….trycloudflare.com/stt/stream?language=en|vi|auto[&engine=turbo|medium.en|phowhisper]&key=$KEY` (or the `X-API-Key` header if the client can set headers):
1. Send **binary** frames: 16 kHz, mono, 16-bit little-endian PCM, 100–250 ms each.
2. To finish, send the text frame `{"type":"end"}`.
3. Receive JSON:
   - `{"type":"ready","engine":…,"language":…,"sample_rate":16000}`
   - `{"type":"partial","text":…,"committed":…,"pending":…}`: `committed` no longer changes, `pending` may. Draw it over the current line.
   - `{"type":"final","text":…,"start":…,"end":…,"language":…,"words":[{word,start,end,probability}]}`: a closed sentence (after ~0.6 s of silence) that **replaces** that sentence's partials.
   - `{"type":"done","seconds":…}` after `end`; `{"type":"error","message":…}` on errors.

**LLM** `POST /chat` with `{"message": "...", "history": [{"role": "user"|"model", "text": "..."}], "system": "..."}` → `{"reply", "model", "seconds"}`. `system` is optional (default: `LLM_SYSTEM_PROMPT`); `GET /chat/config` returns the default prompt.

Python client example: `scripts/stream_client.py`. Browser: the "live" part of `audio_engine/static/index.html` (AudioWorklet → 16 kHz → WebSocket)."""


def cell(kind: str, source: str) -> dict:
    lines = source.splitlines(keepends=True)
    if kind == "markdown":
        return {"cell_type": "markdown", "metadata": {}, "source": lines}
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": lines}


def main() -> None:
    texts = {f: (ROOT / f).read_text(encoding="utf-8").rstrip("\n") for f in FILES}
    hashes = {f: hashlib.sha256(t.encode()).hexdigest()[:16] for f, t in texts.items()}
    cells = [cell("markdown", INTRO), cell("code", SETUP)]
    cells += [cell("code", f"%%writefile /content/Audio-Engine/{f}\n{t}") for f, t in texts.items()]
    cells += [
        cell("code", INSTALL.replace("__HASHES__", json.dumps(hashes, indent=1))),
        cell("code", SETTINGS),
        cell("code", PHOWHISPER),
        cell("markdown", START_MD),
        cell("code", START),
        cell("code", SELF_TEST),
        cell("code", PARALLEL),
        cell("code", LLM_CHECK),
        cell("markdown", USAGE),
    ]
    notebook = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "T4", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(cells)} cells, {len(FILES)} files")


if __name__ == "__main__":
    main()
