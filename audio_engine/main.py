import asyncio
import json
import os
import secrets
import tempfile
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, HTTPException, Query, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import backends, llm, phonemes, streaming
from . import transcribe as stt
from .assess import assess, target_words
from .config import settings

def preload_specs() -> list[str]:
    """Every engine a request can reach: the default, the per-language routes, /assess, and the ready compare engines."""
    specs = [settings.backend, settings.assess_backend, *(s for _, s in settings.routes), *(s for _, s in settings.stream_routes)]
    specs += [s for n, s in settings.compare_engines if engine_info(n, s)["ready"]]
    return list(dict.fromkeys(specs))


@asynccontextmanager
async def lifespan(app: FastAPI):
    if settings.preload:
        for spec in preload_specs():
            print(f"preloading {spec}", flush=True)
            backends.get(spec).load()
    yield


app = FastAPI(title="Audio Engine", version="0.1.0", description="English-learning speech-to-text with Whisper and Qwen3-ASR", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=list(settings.cors_origins), allow_methods=["*"], allow_headers=["*"])

EXT = {"webm": ".webm", "ogg": ".ogg", "mp4": ".mp4", "m4a": ".m4a", "mpeg": ".mp3", "mp3": ".mp3", "wav": ".wav", "x-wav": ".wav", "aiff": ".aiff", "flac": ".flac"}


def key_ok(headers, query) -> bool:
    """API_KEY empty = open. Otherwise the key may come as X-API-Key, a Bearer token or ?key=."""
    if not settings.api_key:
        return True
    auth = headers.get("authorization", "")
    given = headers.get("x-api-key") or (auth[7:].strip() if auth.lower().startswith("bearer ") else "") or query.get("key", "")
    return secrets.compare_digest(given.encode(), settings.api_key.encode())


def require_key(request: Request) -> None:
    if not key_ok(request.headers, request.query_params):
        raise HTTPException(401, "Missing or wrong API key. Send it as the X-API-Key header, a Bearer token, or ?key=.")


async def read_audio(request: Request, file: UploadFile | None) -> tuple[bytes, str]:
    """Accept either a multipart `file` field or a raw audio body (what MediaRecorder blobs send)."""
    limit = settings.max_upload_mb * 1024 * 1024
    if file is not None:
        data, ctype = await file.read(limit + 1), file.content_type or ""
    else:
        data, ctype = await request.body(), request.headers.get("content-type", "")
    if len(data) > limit:
        raise HTTPException(413, f"Audio is larger than {settings.max_upload_mb} MB")
    if not data:
        raise HTTPException(400, "No audio received. Send a multipart `file` or a raw audio body.")
    subtype = ctype.split("/")[-1].split(";")[0].strip().lower()
    return data, EXT.get(subtype, ".webm")


@contextmanager
def temp_audio(data: bytes, suffix: str):
    f = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    try:
        f.write(data)
        f.close()
        yield f.name
    finally:
        os.unlink(f.name)


def run(data: bytes, suffix: str, language: str = "en", backend: str | None = None, target: str | None = None):
    """Transcribe; with a target, also return the phoneme check (None when PHONEME_SCORING is off)."""
    try:
        stt.resolve_language(language, backend)  # reject a bad language before decoding anything
    except ValueError as e:
        raise HTTPException(422, str(e)) from e
    with temp_audio(data, suffix) as path:
        try:
            transcript = stt.transcribe_file(path, language, backend)
        except ImportError as e:  # an engine whose extra is not installed is a server problem, not the audio's
            raise HTTPException(503, f"This STT engine is not installed ({e.name}). See the README for pip install -e \".[qwen]\".") from e
        except Exception as e:  # undecodable audio is a client problem, not a crash
            raise HTTPException(422, f"Could not read this audio ({type(e).__name__}). Send wav, mp3, m4a or webm.") from e
        if target is None or not settings.phoneme_scoring:
            return transcript, None
        try:
            return transcript, phonemes.check(path, target_words(target))
        except Exception as e:  # missing espeak-ng or model: say so instead of a bare 500
            raise HTTPException(503, f"Phoneme scoring failed ({type(e).__name__}: {e}). Install the phoneme extra and espeak-ng, or set PHONEME_SCORING=0.") from e


@app.get("/", include_in_schema=False)
def tester():
    """A small page for trying the engine in the browser (record or upload, then analyse)."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/compare", include_in_schema=False)
def compare_page():
    """Side-by-side page: one recording, several engines (COMPARE_ENGINES)."""
    return FileResponse(Path(__file__).parent / "static" / "compare.html")


def engine_info(name: str, spec: str) -> dict:
    model = backends.parse(spec)[1] or ""
    local = model.startswith(("/", ".", "models/"))
    return {
        "id": name,
        "spec": spec,
        "english_only": model.endswith(".en"),
        # a converted local model that is not there yet; the page shows how to make it
        "ready": not local or (Path(model) / "model.bin").exists(),
    }


@app.get("/engines")
def engines():
    """The engines /stt?engine=... accepts."""
    return [engine_info(name, spec) for name, spec in settings.compare_engines]


@app.get("/health")
def health():
    return {
        "ok": True,
        "model": settings.model,
        "engines": {lang: stt.backend_for(lang) for lang in ("en", "vi", "auto")},
        "assess_engine": settings.assess_backend,
        "phoneme_scoring": settings.phoneme_scoring,
        "multilingual": stt.is_multilingual(),
        "stream_engines": {lang: stream_backend_for(lang) for lang in ("en", "vi", "auto")},
        "auth": bool(settings.api_key),
        "llm": settings.gemini_model if settings.gemini_api_key else None,
    }


@app.post("/stt", dependencies=[Depends(require_key)])
async def speech_to_text(
    request: Request,
    file: UploadFile | None = File(None),
    language: str = Query("en", max_length=4),
    engine: str | None = Query(None, max_length=40),
):
    """Audio in, transcript out (with per-word timings and confidence).

    `language` is `en` by default. Use `vi` (or another ISO code), or `auto` to detect it; this needs a
    multilingual engine (WHISPER_MODEL=small or larger, or STT_ROUTES=vi=qwen3,auto=qwen3).
    `engine` picks one of the names from GET /engines instead of the usual routing.
    """
    spec = None
    if engine is not None:
        spec = dict(settings.compare_engines).get(engine.strip().lower())
        if spec is None:
            raise HTTPException(422, f'Unknown engine "{engine}". Choose one of: {", ".join(n for n, _ in settings.compare_engines)}.')
        if not engine_info(engine, spec)["ready"]:
            raise HTTPException(409, f"The {engine} model is not on this server yet. Run scripts/convert_phowhisper.sh first.")
    data, suffix = await read_audio(request, file)
    return run(data, suffix, language, spec)[0].to_dict()


@app.post("/assess", dependencies=[Depends(require_key)])
async def assess_speech(request: Request, file: UploadFile | None = File(None), target: str = Query(..., min_length=1, max_length=500)):
    """Audio plus the sentence the learner was reading: score and per-word feedback.

    With PHONEME_SCORING=1 each word also gets `phonemes: {expected, heard, score}`.
    """
    data, suffix = await read_audio(request, file)
    transcript, sounds = run(data, suffix, "en", settings.assess_backend, target)
    return assess(target, transcript, sounds)


# ---- LLM on top of the transcripts --------------------------------------------------------------------------------


class Turn(BaseModel):
    role: str = Field(pattern="^(user|model)$")
    text: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    history: list[Turn] = Field(default_factory=list, max_length=40)
    system: str | None = Field(None, max_length=8000)  # None = LLM_SYSTEM_PROMPT
    model: str | None = Field(None, max_length=80)  # None = GEMINI_MODEL; otherwise one of GEMINI_MODELS


@app.get("/chat/config")
def chat_config():
    """The default system prompt, the models callers may pick, and whether a Gemini key is set (never the key itself)."""
    models = list(dict.fromkeys([settings.gemini_model, *settings.gemini_models]))
    return {"ready": bool(settings.gemini_api_key), "model": settings.gemini_model, "models": models, "system": settings.llm_system_prompt}


@app.post("/chat", dependencies=[Depends(require_key)])
async def chat(body: ChatRequest):
    """Send a transcript (plus the conversation so far) to Gemini with a system prompt; returns {reply, model, seconds}."""
    if body.model and body.model not in (settings.gemini_model, *settings.gemini_models):
        raise HTTPException(422, f'Model "{body.model}" is not allowed here. Choose one of: {", ".join(settings.gemini_models)}.')
    try:
        return await asyncio.to_thread(llm.chat, body.message, [t.model_dump() for t in body.history], body.system, body.model)
    except llm.LLMError as e:
        # 503 rather than 502: Cloudflare tunnels replace a 502's body with their own page, hiding Gemini's message
        raise HTTPException(503, str(e)) from e


# ---- live transcription ----------------------------------------------------------------------------------------

_active_streams = 0


def stream_backend_for(language: str) -> str:
    """STREAM_ROUTES entry for the language, else the engine /stt would use."""
    return dict(settings.stream_routes).get(language.strip().lower(), stt.backend_for(language))


def stream_spec(language: str, engine: str | None) -> str:
    """The Whisper engine for a stream, or ValueError with a message for the client."""
    if engine is not None:
        spec = dict(settings.compare_engines).get(engine.strip().lower())
        if spec is None:
            raise ValueError(f'Unknown engine "{engine}". Choose one of: {", ".join(n for n, _ in settings.compare_engines)}.')
        if not engine_info(engine, spec)["ready"]:
            raise ValueError(f"The {engine} model is not on this server yet.")
    else:
        spec = stream_backend_for(language)
    if backends.parse(spec)[0] != "whisper":
        raise ValueError(f"Streaming needs a Whisper engine, but {language} goes to {spec}. Set STREAM_ROUTES, e.g. {language}=whisper:large-v3-turbo.")
    stt.resolve_language(language, spec)
    return spec


def make_session(spec: str, language: str) -> streaming.StreamSession:
    engine = backends.get(spec)

    def decode(audio, lang, final):
        with stt._lock:  # one decode at a time on the GPU, shared with /stt and /assess
            # no temperature fallback: it is slow, and on a stream its sampled retries are where junk comes from
            return engine.decode(audio, lang, settings.beam_size if final else settings.stream_beam_size)

    options = streaming.StreamOptions(
        step_sec=settings.stream_step_sec,
        endpoint_sec=settings.stream_endpoint_sec,
        max_utterance_sec=settings.stream_max_utterance_sec,
        max_stream_sec=settings.stream_max_minutes * 60,
    )
    return streaming.StreamSession(decode, None if language == "auto" else language, options=options)


@app.websocket("/stt/stream")
async def stream_speech(ws: WebSocket, language: str = "en", engine: str | None = None):
    """Live speech to text. See README "Streaming" for the protocol.

    Send binary frames of 16 kHz mono 16-bit little-endian PCM (100-250 ms each), then the text frame
    {"type": "end"}. Receive {"type": "ready"}, then "partial" events (committed text plus pending text that may
    still change) and one "final" event per utterance, which replaces that utterance's partials; {"type": "done"}
    after the end.
    """
    global _active_streams
    if not key_ok(ws.headers, ws.query_params):
        await ws.close(code=1008, reason="Missing or wrong API key")
        return
    await ws.accept()
    try:
        spec = stream_spec(language, engine)
    except ValueError as e:
        await ws.send_json({"type": "error", "message": str(e)})
        await ws.close(code=1003)
        return
    if _active_streams >= settings.stream_max_sessions:
        await ws.send_json({"type": "error", "message": f"The server is busy ({_active_streams} live streams). Try again shortly."})
        await ws.close(code=1013)
        return

    _active_streams += 1
    session = make_session(spec, language)
    wake, ended = asyncio.Event(), asyncio.Event()
    gone = False  # the client disconnected without sending "end"

    async def reader():
        nonlocal gone
        try:
            while not session.over_limit:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    gone = True
                    break
                if msg.get("bytes"):
                    session.feed(msg["bytes"])
                    wake.set()
                elif msg.get("text"):
                    try:
                        if json.loads(msg["text"]).get("type") == "end":
                            break
                    except (ValueError, AttributeError):
                        pass
        except WebSocketDisconnect:
            gone = True
        finally:
            ended.set()
            wake.set()

    task = asyncio.create_task(reader())
    try:
        await ws.send_json({"type": "ready", "engine": spec, "language": language, "sample_rate": streaming.SAMPLE_RATE})
        while True:
            await wake.wait()
            wake.clear()
            while session.ready() and not gone:
                for event in await asyncio.to_thread(session.step):
                    await ws.send_json(event)
            if ended.is_set():
                if not gone:
                    for event in await asyncio.to_thread(session.flush):
                        await ws.send_json(event)
                    reason = "audio limit reached" if session.over_limit else "end"
                    await ws.send_json({"type": "done", "reason": reason, "seconds": round(session.received / streaming.SAMPLE_RATE, 2)})
                    await ws.close()
                break
    except WebSocketDisconnect:
        pass
    except Exception as e:  # tell the client instead of dropping the socket silently
        if not gone:
            try:
                await ws.send_json({"type": "error", "message": f"{type(e).__name__}: {e}"})
                await ws.close(code=1011)
            except Exception:
                pass
    finally:
        task.cancel()
        _active_streams -= 1
