"""A thin Gemini client for trying an LLM on top of the transcripts (POST /chat).

The key comes only from the GEMINI_API_KEY environment variable; it is never logged or sent to the browser.
Plain REST through the standard library, so the server needs no extra package.
"""

import json
import time
import urllib.error
import urllib.request

from .config import settings

URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
RETRIES = 2  # extra tries when Gemini is overloaded


class LLMError(Exception):
    pass


def chat(message: str, history: list[dict] | None = None, system: str | None = None, model: str | None = None) -> dict:
    """history: [{"role": "user" | "model", "text": ...}], oldest first. Returns {reply, model, seconds}."""
    if not settings.gemini_api_key:
        raise LLMError("No Gemini key on this server. Set GEMINI_API_KEY (on Colab: the 🔑 Secrets panel).")
    contents = [{"role": h["role"], "parts": [{"text": h["text"]}]} for h in (history or []) if h.get("text")]
    contents.append({"role": "user", "parts": [{"text": message}]})
    body = {"contents": contents}
    system = settings.llm_system_prompt if system is None else system
    if system.strip():
        body["system_instruction"] = {"parts": [{"text": system}]}
    model = model or settings.gemini_model
    req = urllib.request.Request(
        URL.format(model=model),
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "x-goog-api-key": settings.gemini_api_key},
    )
    t0 = time.perf_counter()
    for attempt in range(RETRIES + 1):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.load(r)
            break
        except urllib.error.HTTPError as e:  # Gemini explains itself in the body (bad key, unknown model, quota)
            if e.code in (429, 500, 503) and attempt < RETRIES:  # "high demand" is common and passes in seconds
                time.sleep(1.5 * (attempt + 1))
                continue
            try:
                detail = json.load(e).get("error", {}).get("message", "")
            except ValueError:
                detail = ""
            raise LLMError(f"Gemini answered {e.code}: {detail or e.reason}") from e
        except urllib.error.URLError as e:
            raise LLMError(f"Could not reach Gemini: {e.reason}") from e
    parts = (data.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
    reply = "".join(p.get("text", "") for p in parts).strip()
    if not reply:
        reason = (data.get("candidates") or [{}])[0].get("finishReason") or data.get("promptFeedback", {}).get("blockReason")
        raise LLMError(f"Gemini returned no text ({reason or 'empty answer'}).")
    return {"reply": reply, "model": model, "seconds": round(time.perf_counter() - t0, 2)}
