"""Streaming without a model: each "word" is a run of constant amplitude, so a fake decoder can read the words
back from the samples, and a fake VAD can find the speech."""

import dataclasses
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from audio_engine import main
from audio_engine.streaming import SAMPLE_RATE as SR
from audio_engine.streaming import StreamOptions, StreamSession
from audio_engine.transcribe import Word

VOCAB = ["", "I", "would", "like", "a", "cup", "of", "coffee", "please", "thanks", "bye"]
WORD, GAP = 0.3, 0.1  # seconds of sound per word, silence between words


def runs(audio):
    """[(value index, start sample, end sample)] for each run of non-zero samples."""
    out, i = [], 0
    while i < len(audio):
        if audio[i] == 0:
            i += 1
            continue
        j = i
        while j < len(audio) and audio[j] == audio[i]:
            j += 1
        out.append((int(round(audio[i] * 100)), i, j))
        i = j
    return out


def fake_decode(audio, language, final):
    words = []
    for k, a, b in runs(audio):
        cut_off = b == len(audio) and (b - a) < WORD * SR - 1  # still being spoken: hear it wrong
        words.append(Word(VOCAB[k][:2] + "~" if cut_off else VOCAB[k], a / SR, b / SR, 0.9))
    return words, language or "en"


def fake_speech(audio):
    spans = []
    for _, a, b in runs(audio):
        if spans and a / SR - spans[-1][1] < 0.3:
            spans[-1] = (spans[-1][0], b / SR)
        else:
            spans.append((a / SR, b / SR))
    return spans


def say(*words, pause_after=0.0):
    parts = []
    for w in words:
        parts += [np.full(int(WORD * SR), VOCAB.index(w) / 100, np.float32), np.zeros(int(GAP * SR), np.float32)]
    parts.append(np.zeros(int(pause_after * SR), np.float32))
    return np.concatenate(parts)


def pcm(audio):
    return (audio * 32768).round().astype("<i2").tobytes()


def stream(audio, chunk=0.25, **opts):
    session = StreamSession(fake_decode, "en", fake_speech, StreamOptions(**opts))
    data, size, events = pcm(audio), int(chunk * SR) * 2, []
    for i in range(0, len(data), size):
        session.feed(data[i : i + size])
        while session.ready():
            events += session.step()
    return session, events + session.flush()


def finals(events):
    return [e for e in events if e["type"] == "final"]


def test_one_sentence_gives_partials_then_one_final():
    _, events = stream(np.concatenate([np.zeros(SR // 2, np.float32), say("I", "would", "like", "coffee", pause_after=1.0)]))
    partials = [e for e in events if e["type"] == "partial"]
    assert partials and any(e["pending"] for e in partials)
    committed = [e["committed"] for e in partials]
    assert all(b.startswith(a) for a, b in zip(committed, committed[1:]))  # committed text never changes, only grows
    assert all("~" not in c for c in committed)  # half-heard words never get committed
    [final] = finals(events)
    assert final["text"] == "I would like coffee"
    assert final["start"] == pytest.approx(0.5, abs=0.01) and final["end"] == pytest.approx(0.5 + 3 * 0.4 + 0.3, abs=0.01)
    assert final["words"][0] == {"word": "I", "start": 0.5, "end": 0.8, "probability": 0.9}


def test_final_comes_at_the_pause_not_at_the_end_of_the_stream():
    audio = np.concatenate([say("cup", "of", "coffee", pause_after=1.5), say("thanks", pause_after=0.2)])
    session = StreamSession(fake_decode, "en", fake_speech, StreamOptions())
    data, size, before_second = pcm(audio), int(0.25 * SR) * 2, None
    events = []
    for i in range(0, len(data), size):
        session.feed(data[i : i + size])
        while session.ready():
            events += session.step()
        if before_second is None and i / 2 / SR >= 1.6:
            before_second = list(events)
    assert [f["text"] for f in finals(before_second)] == ["cup of coffee"]
    events += session.flush()
    second = finals(events)[1]
    assert second["text"] == "thanks" and second["start"] == pytest.approx(1.2 + 1.5, abs=0.01)  # times are stream time


def test_silence_alone_sends_nothing_and_keeps_the_buffer_short():
    session, events = stream(np.zeros(5 * SR, np.float32))
    assert events == [] and len(session.audio) <= 0.75 * SR


def test_someone_who_never_pauses_is_cut_at_a_committed_word():
    words = ["I", "would", "like", "a", "cup", "of", "coffee", "please"] * 2
    session, events = stream(say(*words, pause_after=0.2), max_utterance_sec=2.0)
    texts = [f["text"] for f in finals(events)]
    assert len(texts) >= 3
    assert " ".join(texts).split() == words  # nothing lost or repeated across the cuts
    assert len(session.audio) < 2.5 * SR


def test_noise_that_was_shown_is_cleared():
    calls = iter([[(0.0, 0.3)], []])
    session = StreamSession(lambda a, lang, final: ([Word("hm", 0.0, 0.3, 0.5)] if not final else [], "en"), "en",
                            lambda a: next(calls, []), StreamOptions())
    session.feed(pcm(np.full(SR // 2, 0.01, np.float32)))
    assert session.step()[0]["text"] == "hm"
    session.feed(pcm(np.zeros(SR // 2, np.float32)))
    assert session.step() == [{"type": "partial", "text": "", "committed": "", "pending": ""}]


def test_feed_keeps_half_a_sample_for_the_next_chunk():
    session = StreamSession(fake_decode, "en", fake_speech)
    data = pcm(np.array([0.5, -0.25], np.float32))
    session.feed(data[:3])
    session.feed(data[3:])
    session._absorb()
    assert session.audio.tolist() == [0.5, -0.25]


# ---- WebSocket and API key -------------------------------------------------------------------------------------


@pytest.fixture()
def ws_client(monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, routes=(), stream_routes=(), api_key=""))
    monkeypatch.setattr(main.stt, "settings", dataclasses.replace(main.stt.settings, backend="whisper:large-v3-turbo", routes=()))
    monkeypatch.setattr(main, "make_session", lambda spec, language: StreamSession(fake_decode, language, fake_speech))
    return TestClient(main.app)


def run_ws(client, url, audio):
    with client.websocket_connect(url) as ws:
        events = [ws.receive_json()]
        data = pcm(audio)
        for i in range(0, len(data), 8000):
            ws.send_bytes(data[i : i + 8000])
        ws.send_text(json.dumps({"type": "end"}))
        while events[-1]["type"] not in ("done", "error"):
            events.append(ws.receive_json())
    return events


def test_websocket_stream(ws_client):
    events = run_ws(ws_client, "/stt/stream?language=en", say("I", "would", "like", "a", "cup", "of", "coffee", pause_after=1.0))
    assert events[0] == {"type": "ready", "engine": "whisper:large-v3-turbo", "language": "en", "sample_rate": 16000}
    assert [f["text"] for f in finals(events)] == ["I would like a cup of coffee"]
    assert any(e["type"] == "partial" for e in events) and events[-1]["type"] == "done"


def test_websocket_rejects_a_non_whisper_engine(ws_client, monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, stream_routes=(("vi", "qwen3"),)))
    with ws_client.websocket_connect("/stt/stream?language=vi") as ws:
        msg = ws.receive_json()
    assert msg["type"] == "error" and "Whisper" in msg["message"]


def test_api_key(ws_client, monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, api_key="s3cret"))
    monkeypatch.setattr(main.stt, "transcribe_file", lambda path, language="en", backend=None: main.stt.Transcript("hi", "en", 1.0))
    assert ws_client.post("/stt", content=b"x").status_code == 401
    assert ws_client.post("/stt", content=b"x", headers={"X-API-Key": "wrong"}).status_code == 401
    assert ws_client.post("/stt", content=b"x", headers={"X-API-Key": "s3cret"}).status_code == 200
    assert ws_client.post("/stt", content=b"x", headers={"Authorization": "Bearer s3cret"}).status_code == 200
    assert ws_client.post("/stt?key=s3cret", content=b"x").status_code == 200
    assert ws_client.get("/health").json()["auth"] is True  # health and the test pages stay open
    with pytest.raises(WebSocketDisconnect) as closed:
        with ws_client.websocket_connect("/stt/stream") as ws:
            ws.receive_json()
    assert closed.value.code == 1008
    assert run_ws(ws_client, "/stt/stream?key=s3cret", say("bye", pause_after=0.8))[-1]["type"] == "done"


def test_a_server_that_fell_behind_still_splits_at_the_pause():
    """All the audio arrives at once (the decoder was busy): the pause is inside the buffer, not at its end."""
    session = StreamSession(fake_decode, "en", fake_speech, StreamOptions())
    session.feed(pcm(np.concatenate([say("cup", "of", "coffee", pause_after=1.0), say("thanks", "bye")])))
    events = session.step()
    assert [f["text"] for f in finals(events)] == ["cup of coffee"]
    assert events[-1]["type"] == "partial" and "thanks" in events[-1]["text"]
    assert [f["text"] for f in finals(session.flush())] == ["thanks bye"]


def test_flush_leaves_out_trailing_silence_and_splits_at_pauses():
    seen = []
    session = StreamSession(lambda a, lang, final: (seen.append(len(a) / SR), fake_decode(a, lang, final))[1], "en", fake_speech, StreamOptions())
    session.feed(pcm(np.concatenate([say("cup", pause_after=1.0), say("bye", pause_after=3.0)])))
    events = session.flush()
    assert [f["text"] for f in finals(events)] == ["cup", "bye"]
    assert max(seen) < 2.0  # neither decode got the 3 s of silence at the end


def test_whisper_drops_segments_squeezed_into_the_end():
    from types import SimpleNamespace as NS

    from audio_engine.backends.whisper import plausible

    real = NS(start=0.0, end=3.8, words=[0] * 9)  # 9 words in 3.8 s
    junk = NS(start=3.8, end=4.0, words=[0] * 20)  # 20 words in 0.2 s
    short = NS(start=3.9, end=3.9, words=[0])  # one word with a zero-length timing is still fine
    assert plausible(real) and not plausible(junk) and plausible(short)


def test_chat_passes_the_system_prompt_and_history(ws_client, monkeypatch):
    seen = {}

    def fake_chat(message, history, system, model=None):
        seen.update(message=message, history=history, system=system)
        return {"reply": "Nice! What size?", "model": "gemini-test", "seconds": 0.1}

    monkeypatch.setattr(main.llm, "chat", fake_chat)
    r = ws_client.post("/chat", json={"message": "I want coffee", "history": [{"role": "model", "text": "Hi!"}], "system": "Be brief."})
    assert r.status_code == 200 and r.json()["reply"] == "Nice! What size?"
    assert seen == {"message": "I want coffee", "history": [{"role": "model", "text": "Hi!"}], "system": "Be brief."}
    assert ws_client.post("/chat", json={"message": "x", "history": [{"role": "system", "text": "y"}]}).status_code == 422


def test_chat_without_a_gemini_key_says_so(ws_client, monkeypatch):
    monkeypatch.setattr(main.llm, "settings", dataclasses.replace(main.llm.settings, gemini_api_key=""))
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, gemini_api_key=""))
    r = ws_client.post("/chat", json={"message": "hello"})
    assert r.status_code == 503 and "GEMINI_API_KEY" in r.json()["detail"]
    config = ws_client.get("/chat/config").json()
    assert config["ready"] is False and "Talkwise" in config["system"] and "key" not in config


def test_llm_retries_when_gemini_is_busy(monkeypatch):
    import io
    import urllib.error

    from audio_engine import llm

    monkeypatch.setattr(llm, "settings", dataclasses.replace(llm.settings, gemini_api_key="test", gemini_model="m"))
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)
    calls = []

    def fake_urlopen(req, timeout):
        calls.append(json.loads(req.data))
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 503, "busy", {}, io.BytesIO(b'{"error": {"message": "high demand"}}'))
        return io.BytesIO(json.dumps({"candidates": [{"content": {"parts": [{"text": "Hi there!"}]}}]}).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    assert llm.chat("hello", system="Be kind.")["reply"] == "Hi there!"
    assert len(calls) == 2 and calls[0]["system_instruction"] == {"parts": [{"text": "Be kind."}]}


def test_chat_model_must_be_on_the_list(ws_client, monkeypatch):
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, gemini_model="a", gemini_models=("a", "b")))
    picked = []
    monkeypatch.setattr(main.llm, "chat", lambda m, h, s, model=None: picked.append(model) or {"reply": "ok", "model": model or "a", "seconds": 0})
    assert ws_client.post("/chat", json={"message": "hi", "model": "b"}).json()["model"] == "b"
    assert ws_client.post("/chat", json={"message": "hi", "model": "gemini-ultra"}).status_code == 422
    assert ws_client.get("/chat/config").json()["models"] == ["a", "b"]
