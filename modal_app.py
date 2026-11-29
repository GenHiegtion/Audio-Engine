"""Deploy the Audio Engine (STT + streaming + LLM test) on Modal.

One-time setup:
    pip install modal && modal setup
    modal secret create audio-engine API_KEY=... GEMINI_API_KEY=...   # or create it in the dashboard
Then:
    modal run modal_app.py::prepare     # downloads the models and converts PhoWhisper into a Volume (~5 min, once)
    modal deploy modal_app.py           # prints the https URL; the same URL serves wss:// for /stt/stream
"""

import subprocess

import modal

app = modal.App("audio-engine")

MODELS = "/models"  # Volume mount: Hugging Face cache plus the converted PhoWhisper
PHO = f"{MODELS}/phowhisper-medium"

secret = modal.Secret.from_name("audio-engine")  # API_KEY, GEMINI_API_KEY (and optionally GEMINI_MODEL, LLM_SYSTEM_PROMPT)
models = modal.Volume.from_name("audio-engine-models", create_if_missing=True)

# CUDA 12 + cuDNN 9 are what faster-whisper / CTranslate2 need on the GPU
base = modal.Image.from_registry("nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04", add_python="3.11")

web_image = (
    base.apt_install("ffmpeg")
    .pip_install("av>=11,<16", "fastapi>=0.162.0", "faster-whisper>=1.2.1", "python-multipart>=0.0.32", "uvicorn[standard]>=0.54.0")
    .env({
        "PYTHONPATH": "/root",
        "HF_HOME": f"{MODELS}/hf",
        "WHISPER_DEVICE": "cuda",
        "WHISPER_COMPUTE_TYPE": "float16",
        "WHISPER_MODEL": "large-v3-turbo",  # /stt, /assess and streaming for English / auto
        "COMPARE_ENGINES": f"turbo=whisper:large-v3-turbo,medium.en=whisper:medium.en,phowhisper=whisper:{PHO}",
        "STT_ROUTES": f"vi=whisper:{PHO}",
        "STREAM_ROUTES": f"vi=whisper:{PHO}",
        "PRELOAD": "1",
        "CORS_ORIGINS": "*",
        "STREAM_BEAM_SIZE": "1",
        "STREAM_STEP_SEC": "0.5",
        "STREAM_ENDPOINT_SEC": "0.6",
        "STREAM_MAX_SESSIONS": "6",
    })
    .add_local_dir("audio_engine", "/root/audio_engine", ignore=["__pycache__", "*.pyc"])
)

prep_image = (
    base.pip_install("faster-whisper>=1.2.1", "ctranslate2", "transformers>=4.45", "torch>=2.6", "huggingface-hub")
    .env({"HF_HOME": f"{MODELS}/hf"})
)


@app.function(image=prep_image, volumes={MODELS: models}, timeout=3600)
def prepare():
    """Run once: put the three engines' weights on the Volume so the server starts without downloading."""
    from faster_whisper.utils import download_model

    for name in ("large-v3-turbo", "medium.en"):
        print("downloading", name, flush=True)
        download_model(name)
    import os

    if not os.path.exists(f"{PHO}/model.bin"):
        print("converting PhoWhisper-medium", flush=True)
        subprocess.run(
            ["ct2-transformers-converter", "--model", "vinai/PhoWhisper-medium", "--output_dir", PHO,
             "--quantization", "float16", "--copy_files", "tokenizer.json", "preprocessor_config.json"],
            check=True,
        )
    models.commit()
    print("ready:", os.listdir(MODELS))


@app.function(
    image=web_image,
    gpu="T4",
    secrets=[secret],
    volumes={MODELS: models},
    scaledown_window=300,  # keep the GPU for 5 minutes after the last request (cold start is ~30-60 s)
    max_containers=1,      # one process holds the GPU lock; a T4 keeps up with about 3-4 streams
    timeout=3600,
)
@modal.concurrent(max_inputs=8)
@modal.asgi_app()
def web():
    from audio_engine.main import app as fastapi_app

    return fastapi_app
