"""Stream an audio file to /stt/stream as if someone were speaking it live, and print what comes back.

    python scripts/stream_client.py speech.wav --url wss://….trycloudflare.com --key <API_KEY> --language en
    python scripts/stream_client.py speech.wav --fast        # send as fast as possible instead of real time

It also measures latency: for each final, how long after the end of that sentence's audio was sent it arrived.
Needs `websockets` (comes with uvicorn[standard]) and faster-whisper (for decoding any audio format to 16 kHz).
"""

import argparse
import asyncio
import json
import time

import numpy as np
import websockets
from faster_whisper import decode_audio

SR = 16000


async def main(args):
    audio = decode_audio(args.audio, sampling_rate=SR)
    pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
    url = f"{args.url.rstrip('/')}/stt/stream?language={args.language}" + (f"&engine={args.engine}" if args.engine else "")
    headers = {"X-API-Key": args.key} if args.key else {}
    frame = int(args.chunk * SR) * 2
    lags = []

    async with websockets.connect(url, additional_headers=headers, max_size=None) as ws:
        print(json.loads(await ws.recv()))  # ready, or an error
        t0 = time.perf_counter()

        async def sender():
            for i in range(0, len(pcm), frame):
                await ws.send(pcm[i : i + frame])
                if not args.fast:  # pace like a live microphone
                    await asyncio.sleep(max(0, t0 + (i + frame) / 2 / SR - time.perf_counter()))
            await ws.send(json.dumps({"type": "end"}))

        task = asyncio.create_task(sender())
        async for raw in ws:
            m = json.loads(raw)
            now = time.perf_counter() - t0
            if m["type"] == "partial":
                print(f"{now:6.2f}s  … {m['committed']} \033[2m{m['pending']}\033[0m")
            elif m["type"] == "final":
                lag = now - m["end"] if not args.fast else None
                if lag is not None:
                    lags.append(lag)
                print(f"{now:6.2f}s  ✔ [{m['start']:.1f}-{m['end']:.1f}] {m['text']}" + (f"   (+{lag:.2f}s after speech)" if lag is not None else ""))
            else:
                print(f"{now:6.2f}s  {m}")
                if m["type"] in ("done", "error"):
                    break
        await task
    if lags:
        print(f"final latency after the end of speech: mean {np.mean(lags):.2f}s, max {np.max(lags):.2f}s "
              "(includes the pause the server waits for, STREAM_ENDPOINT_SEC)")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("audio")
    p.add_argument("--url", default="ws://localhost:8020", help="ws://host:port or wss://… (https URLs: use wss)")
    p.add_argument("--key", default=None, help="API key, if the server has API_KEY set")
    p.add_argument("--language", default="en")
    p.add_argument("--engine", default=None, help="an engine name from GET /engines (default: the server's routing)")
    p.add_argument("--chunk", type=float, default=0.2, help="seconds of audio per frame")
    p.add_argument("--fast", action="store_true", help="do not wait between frames")
    asyncio.run(main(p.parse_args()))
