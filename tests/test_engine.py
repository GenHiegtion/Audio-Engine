import dataclasses
import shutil

import pytest
from fastapi.testclient import TestClient

from audio_engine import backends, main, phonemes
from audio_engine import transcribe as stt
from audio_engine.assess import assess, normalize
from audio_engine.bench import edits, norm
from audio_engine.transcribe import Transcript, Word


def tr(text: str, prob: float = 0.95, overrides: dict[int, float] | None = None) -> Transcript:
    words = [Word(w, i * 0.4, i * 0.4 + 0.3, (overrides or {}).get(i, prob)) for i, w in enumerate(text.split())]
    return Transcript(text=text, language="en", duration=3.0, words=words)


def test_normalize():
    assert normalize("Coffee,") == "coffee"
    assert normalize("I’d") == "i'd"
    assert normalize("...") == ""


def test_perfect_reading_scores_high():
    r = assess("I would like a cup of coffee, please.", tr("I would like a cup of coffee please"))
    assert r["score"] >= 95 and all(w["ok"] for w in r["words"])
    assert [w["word"] for w in r["words"]][-2:] == ["coffee,", "please."]  # display keeps the original spelling


def test_wrong_word_is_flagged_with_what_was_heard():
    r = assess("I would like a cup of coffee", tr("I would like a cup of toffee"))
    bad = [w for w in r["words"] if not w["ok"]]
    assert [w["word"] for w in bad] == ["coffee"] and 'Heard "toffee"' in bad[0]["tip"]
    assert 70 <= r["score"] < 95


def test_missing_and_extra_words():
    r = assess("I would like a cup of coffee", tr("I like a very big cup of coffee"))
    missing = [w["word"] for w in r["words"] if not w["ok"]]
    assert missing == ["would"] and r["words"][1]["tip"] == "This word was missing."
    assert r["extra"] == ["very", "big"]


def test_low_confidence_match_counts_as_unclear():
    r = assess("thirty three thieves", tr("thirty three thieves", overrides={2: 0.2}))
    assert r["words"][2]["ok"] is False and "Hard to hear" in r["words"][2]["tip"]
    assert 50 < r["score"] < 95


def test_nothing_heard():
    r = assess("hello there", Transcript(text="", language="en", duration=1.0, words=[]))
    assert r["score"] == 0 and "could not hear" in r["summary"]


@pytest.fixture()
def client(monkeypatch):
    seen = {}

    def fake(path, language="en", backend=None):
        seen["suffix"] = str(path)[str(path).rfind("."):]
        seen["language"] = language
        seen["backend"] = backend
        return tr("I would like a coffee")

    monkeypatch.setattr(main.stt, "transcribe_file", fake)
    c = TestClient(main.app)
    c.seen = seen
    return c


def test_health(client):
    assert client.get("/health").json()["ok"] is True


def test_stt_raw_body_and_multipart(client):
    r = client.post("/stt", content=b"fake-audio", headers={"content-type": "audio/webm;codecs=opus"})
    assert r.status_code == 200 and r.json()["text"] == "I would like a coffee" and client.seen["suffix"] == ".webm"
    r = client.post("/stt", files={"file": ("a.wav", b"fake", "audio/wav")})
    assert r.status_code == 200 and client.seen["suffix"] == ".wav"
    assert r.json()["words"][0]["word"] == "I"


def test_assess_endpoint(client):
    r = client.post("/assess?target=I would like a coffee", content=b"x", headers={"content-type": "audio/webm"})
    assert r.status_code == 200 and r.json()["score"] >= 95
    assert [w["word"] for w in r.json()["heard_words"]] == ["I", "would", "like", "a", "coffee"]
    assert client.post("/assess", content=b"x", headers={"content-type": "audio/webm"}).status_code == 422  # target required


def test_empty_and_oversized_audio(client, monkeypatch):
    assert client.post("/stt", content=b"", headers={"content-type": "audio/webm"}).status_code == 400
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, max_upload_mb=0))
    assert client.post("/stt", content=b"abc", headers={"content-type": "audio/webm"}).status_code == 413


def test_language_param_is_passed_through(client, monkeypatch):
    monkeypatch.setattr(main.stt, "resolve_language", lambda lang, backend=None: None)  # pretend a multilingual model
    r = client.post("/stt?language=vi", content=b"x", headers={"content-type": "audio/wav"})
    assert r.status_code == 200 and client.seen["language"] == "vi"
    client.post("/stt", content=b"x", headers={"content-type": "audio/wav"})
    assert client.seen["language"] == "en"  # English stays the default


def test_resolve_language_rules():
    assert stt.resolve_language("en", "whisper:base.en") == "en"
    assert stt.resolve_language("vi", "whisper:small") == "vi"
    assert stt.resolve_language(" VI ", "whisper:small") == "vi"
    assert stt.resolve_language("auto", "whisper:small") is None
    for bad in ("vi", "auto"):  # English-only model cannot do these
        with pytest.raises(ValueError, match="only understands English"):
            stt.resolve_language(bad, "whisper:base.en")
    for bad in ("english", "v1", "", "e"):
        with pytest.raises(ValueError, match="Unknown language"):
            stt.resolve_language(bad, "whisper:small")
    assert stt.resolve_language("vi", "qwen3") == "vi"  # checking a language never loads the model
    with pytest.raises(ValueError, match="Qwen3-ASR does not support"):
        stt.resolve_language("sw", "qwen3")
    with pytest.raises(ValueError, match="Unknown STT engine"):
        stt.resolve_language("en", "parakeet")


def test_stt_rejects_unsupported_language_with_a_clear_message(client, monkeypatch):
    monkeypatch.setattr(stt, "settings", dataclasses.replace(stt.settings, backend="whisper:base.en", routes=()))
    r = client.post("/stt?language=vi", content=b"x", headers={"content-type": "audio/wav"})
    assert r.status_code == 422 and "only understands English" in r.json()["detail"]
    assert client.post("/stt?language=klingon", content=b"x", headers={"content-type": "audio/wav"}).status_code == 422


def test_health_reports_multilingual(client):
    assert client.get("/health").json()["multilingual"] is stt.is_multilingual()


def test_undecodable_audio_is_a_422(monkeypatch):
    def boom(path, language="en", backend=None):
        raise RuntimeError("bad data")

    monkeypatch.setattr(main.stt, "transcribe_file", boom)
    r = TestClient(main.app).post("/stt", content=b"nope", headers={"content-type": "audio/wav"})
    assert r.status_code == 422 and "Could not read" in r.json()["detail"]


def test_routes_pick_an_engine_per_language(monkeypatch):
    monkeypatch.setattr(stt, "settings", dataclasses.replace(stt.settings, backend="whisper", routes=(("vi", "qwen3"), ("auto", "qwen3:Qwen/Qwen3-ASR-1.7B"))))
    assert stt.backend_for("en") == "whisper"
    assert stt.backend_for(" VI ") == "qwen3"
    assert stt.backend_for("auto") == "qwen3:Qwen/Qwen3-ASR-1.7B"
    assert backends.get("qwen3:Qwen/Qwen3-ASR-1.7B").model == "Qwen/Qwen3-ASR-1.7B"
    assert backends.get("whisper:/models/phowhisper").model == "/models/phowhisper"  # a local path keeps its slashes


def test_settings_parse_routes():
    from audio_engine.config import _routes

    assert _routes(" vi = qwen3 , auto=qwen3:Qwen/Qwen3-ASR-1.7B,bad,=x") == (("vi", "qwen3"), ("auto", "qwen3:Qwen/Qwen3-ASR-1.7B"))


def test_assess_uses_the_assess_engine(client):
    client.post("/assess?target=hello", content=b"x", headers={"content-type": "audio/webm"})
    assert client.seen["backend"] == main.settings.assess_backend and client.seen["language"] == "en"


def test_missing_engine_is_a_503(monkeypatch):
    def missing(path, language="en", backend=None):
        raise ModuleNotFoundError("No module named 'qwen_asr'", name="qwen_asr")

    monkeypatch.setattr(main.stt, "transcribe_file", missing)
    r = TestClient(main.app).post("/stt", content=b"x", headers={"content-type": "audio/wav"})
    assert r.status_code == 503 and "qwen_asr" in r.json()["detail"]


def test_health_lists_engines(client):
    h = client.get("/health").json()
    assert set(h["engines"]) == {"en", "vi", "auto"} and h["assess_engine"] == "whisper"


def test_words_without_confidence_count_as_clear():
    t = Transcript(text="hello there", language="en", duration=1.0, words=[Word("hello", 0, 0.4, None), Word("there", 0.5, 0.9, None)])
    r = assess("hello there", t)
    assert r["score"] == 100 and all(w["ok"] for w in r["words"])


# --- phoneme check ---------------------------------------------------------------------------------------


def test_canonical_merges_close_sounds_and_splits_glued_units():
    assert phonemes.canonical("ˈɑːɹ") == ["ɑ", "ɹ"]
    assert phonemes.canonical("əl") == ["ə", "l"]
    assert phonemes.canonical("ɐ") == ["ə"]
    assert phonemes.canonical("θ") == ["θ"]  # the sounds learners swap stay distinct
    assert phonemes.same("ɾ", "t") and phonemes.same("d", "ɾ") and not phonemes.same("t", "d")


def test_align_finds_th_said_as_s():
    want = [["aɪ"], ["θ", "ɪ", "ŋ", "k"], ["s", "oʊ"]]
    r = phonemes.align(want, ["aɪ", "s", "ɪ", "ŋ", "k", "s", "oʊ"])
    assert [w["score"] for w in r] == [1.0, 0.75, 1.0]
    assert r[1]["heard"] == "sɪŋk" and r[1]["tip"] == "Sounds like /s/ instead of /θ/."


def test_align_reports_a_dropped_final_consonant():
    r = phonemes.align([["k", "æ", "t"]], ["k", "æ"])
    assert r[0]["score"] == 0.67 and r[0]["tip"] == "The /t/ sound was missing."


def test_align_extra_sound_inside_a_word_costs_but_between_words_does_not():
    inside = phonemes.align([["s", "t", "ɑ", "p"]], ["s", "ə", "t", "ɑ", "p"])
    assert inside[0]["score"] == 0.8
    between = phonemes.align([["h", "aɪ"], ["j", "uː"]], ["h", "aɪ", "ə", "j", "uː"])
    assert [w["score"] for w in between] == [1.0, 1.0]


def test_phonemes_flag_a_word_whisper_accepted():
    sounds = [
        {"expected": "aɪ", "heard": "aɪ", "score": 1.0, "tip": ""},
        {"expected": "θɪŋk", "heard": "sɪŋk", "score": 0.5, "tip": "Sounds like /s/ instead of /θ/."},
    ]
    plain = assess("I think", tr("I think"))
    r = assess("I think", tr("I think"), sounds)
    assert r["words"][1]["ok"] is False and "/s/" in r["words"][1]["tip"]
    assert r["words"][1]["phonemes"] == {"expected": "θɪŋk", "heard": "sɪŋk", "score": 50}
    assert r["score"] < plain["score"]


@pytest.mark.skipif(not (shutil.which("espeak-ng") or shutil.which("espeak")), reason="espeak-ng not installed")
def test_expected_phonemes_from_espeak():
    think, car = phonemes.expected(["think", "car"])
    assert think == ["θ", "ɪ", "ŋ", "k"] and car == ["k", "ɑ", "ɹ"]


# --- benchmark helpers -----------------------------------------------------------------------------------


def test_bench_normalises_text_but_keeps_vietnamese_tones():
    assert norm("Cà phê sữa đá, nhé!") == "cà phê sữa đá nhé"
    assert norm("I’d like it — please.") == "i'd like it please"


def test_edit_distance():
    assert edits("a b c".split(), "a x c d".split()) == 2
    assert edits(list("sữa"), list("sua")) == 1


# --- compare page ----------------------------------------------------------------------------------------


@pytest.fixture()
def compare_engines(monkeypatch, tmp_path):
    ready = tmp_path / "pho"
    ready.mkdir()
    (ready / "model.bin").write_bytes(b"")
    engines = (("turbo", "whisper:large-v3-turbo"), ("medium.en", "whisper:medium.en"),
               ("pho", f"whisper:{ready}"), ("missing", "whisper:models/not-there"))
    monkeypatch.setattr(main, "settings", dataclasses.replace(main.settings, compare_engines=engines))


def test_engines_lists_readiness(client, compare_engines):
    got = {e["id"]: e for e in client.get("/engines").json()}
    assert got["turbo"]["ready"] and got["pho"]["ready"] and not got["missing"]["ready"]
    assert got["medium.en"]["english_only"] and not got["turbo"]["english_only"]


def test_stt_engine_picks_an_allowed_spec(client, compare_engines, monkeypatch):
    monkeypatch.setattr(main.stt, "resolve_language", lambda lang, backend=None: None)
    r = client.post("/stt?engine=Turbo&language=auto", content=b"x", headers={"content-type": "audio/webm"})
    assert r.status_code == 200 and client.seen["backend"] == "whisper:large-v3-turbo"
    assert client.post("/stt?engine=whisper:tiny", content=b"x", headers={"content-type": "audio/webm"}).status_code == 422
    r = client.post("/stt?engine=missing", content=b"x", headers={"content-type": "audio/webm"})
    assert r.status_code == 409 and "convert_phowhisper" in r.json()["detail"]


def test_english_only_engine_rejects_vietnamese(client, compare_engines):
    r = client.post("/stt?engine=medium.en&language=vi", content=b"x", headers={"content-type": "audio/webm"})
    assert r.status_code == 422 and "only understands English" in r.json()["detail"]


def test_compare_page_is_served(client):
    assert "So sánh STT" in client.get("/compare").text


# --- latency test helpers --------------------------------------------------------------------------------


def test_latency_percentile_is_nearest_rank():
    from audio_engine.latency import percentile

    runs = [0.5, 0.1, 0.4, 0.2, 0.3]
    assert percentile(runs, 50) == 0.3 and percentile(runs, 90) == 0.5 and percentile(runs, 0) == 0.1
    assert percentile([0.7], 90) == 0.7


def test_latency_clip_has_the_exact_length():
    import numpy as np

    from audio_engine.latency import SAMPLE_RATE, make_clip

    seeds = [np.ones(SAMPLE_RATE, dtype=np.float32), np.ones(SAMPLE_RATE // 2, dtype=np.float32)]
    for seconds in (0.5, 2, 7.5):
        assert len(make_clip(seeds, seconds)) == int(seconds * SAMPLE_RATE)


def test_latency_budget_and_languages():
    from audio_engine.latency import languages_for, parse_budget

    assert parse_budget(["5=1.0", "10=1.5"]) == {5.0: 1.0, 10.0: 1.5} and parse_budget(None) == {}
    assert languages_for("medium.en", "whisper:medium.en") == ["en"]
    assert languages_for("phowhisper", "whisper:models/phowhisper-medium") == ["vi"]
    assert languages_for("turbo", "whisper:large-v3-turbo") == ["en", "vi"]


def test_default_and_explicit_spec_share_one_engine():
    assert backends.get("whisper") is backends.get(f"whisper:{backends.settings.model}")
    assert backends.get("qwen3") is backends.get(f"qwen3:{backends.settings.qwen_model}")


def test_preload_loads_each_reachable_engine_once(monkeypatch):
    loaded = []

    class Fake:
        def __init__(self, spec):
            self.spec = spec

        def load(self):
            loaded.append(self.spec)

    monkeypatch.setattr(main, "settings", dataclasses.replace(
        main.settings, preload=True, backend="whisper", assess_backend="whisper",
        routes=(("vi", "whisper:models/x"),), compare_engines=(("turbo", "whisper:large-v3-turbo"), ("gone", "whisper:models/not-there")),
    ))
    monkeypatch.setattr(main.backends, "get", Fake)
    with TestClient(main.app):
        pass
    assert loaded == ["whisper", "whisper:models/x", "whisper:large-v3-turbo"]


def test_assess_gives_each_word_a_score_and_short_error():
    from audio_engine.assess import assess
    from audio_engine.transcribe import Transcript, Word

    heard = Transcript(
        text="I like peace",
        language="en",
        duration=1.0,
        words=[Word("I", 0, 0.1, 0.9), Word(" like", 0.1, 0.3, 0.2), Word(" peace", 0.3, 0.6, 0.9)],
    )
    words = assess("I like coffee please", heard)["words"]
    assert [(w["word"], w["error"]) for w in words] == [
        ("I", None),
        ("like", "unclear"),
        ("coffee", "heard:peace"),
        ("please", "missing"),
    ]
    assert words[0]["score"] == 97 and words[1]["score"] == 50 and words[3]["score"] == 0
