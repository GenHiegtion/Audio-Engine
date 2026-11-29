"""Gradio page to compare STT engines side by side; made for a Kaggle GPU with a public share link.

    python -m audio_engine.gradio_app                # http://localhost:7860
    python -m audio_engine.gradio_app --share        # also a public https link (lasts while the process runs)

The engines are COMPARE_ENGINES (default: large-v3-turbo, medium.en, PhoWhisper-medium). Set UI_PASSWORD to
require a login (user "talkwise"), which you want whenever the link is shared.
Needs: pip install -e ".[ui]"
"""

import argparse
import html
import os
import time
from pathlib import Path

import gradio as gr

from . import backends
from .bench import edits, norm
from .config import settings
from .transcribe import transcribe_file

NOTES = {"turbo": "đa ngôn ngữ", "medium.en": "chỉ tiếng Anh", "phowhisper": "chỉ tiếng Việt"}


def ready(spec: str) -> bool:
    model = backends.parse(spec)[1] or ""
    return not model.startswith(("/", ".", "models/")) or (Path(model) / "model.bin").exists()


def english_only(spec: str) -> bool:
    return (backends.parse(spec)[1] or "").endswith(".en")


def words_html(transcript) -> str:
    """The transcript with low-confidence words underlined (amber under 80%, red under 50%)."""
    if not transcript.words:
        return html.escape(transcript.text or "(không nghe thấy gì)")
    parts = []
    for w in transcript.words:
        p = 1.0 if w.probability is None else w.probability
        color = "#e0453a" if p < 0.5 else "#e8a317" if p < 0.8 else "transparent"
        parts.append(
            f'<span title="{w.start:.2f}–{w.end:.2f} s · {round(p * 100)}%" '
            f'style="border-bottom:2px solid {color}">{html.escape(w.word)}</span>'
        )
    return " ".join(parts)


def compare(audio_path: str | None, language: str, picked: list[str], reference: str):
    """Runs the picked engines one by one, updating the table and the transcripts after each."""
    if not audio_path:
        raise gr.Error("Ghi âm hoặc tải lên một file audio trước.")
    if not picked:
        raise gr.Error("Chọn ít nhất một engine.")
    engines = dict(settings.compare_engines)
    ref = norm(reference).split()
    rows, cards = [], []
    for name in picked:
        spec = engines[name]
        sent = "en" if english_only(spec) else language
        t0 = time.perf_counter()
        try:
            tr = transcribe_file(audio_path, sent, spec)
        except Exception as e:
            rows.append([name, sent, "-", "-", "-", f"Lỗi: {e}"])
            cards.append(f"<h4>{html.escape(name)}</h4><p style='color:#e0453a'>{html.escape(str(e))}</p>")
            yield rows, "".join(cards)
            continue
        secs = time.perf_counter() - t0
        wer = f"{round(100 * edits(ref, norm(tr.text).split()) / len(ref))}%" if ref else "-"
        lang = tr.language + (f" ({round(100 * tr.language_probability)}%)" if tr.language_probability < 1 else "")
        rows.append([name, sent, f"{secs:.1f}", lang, wer, tr.text])
        cards.append(
            f"<h4 style='margin:14px 0 4px'>{html.escape(name)} "
            f"<small style='opacity:.6'>{html.escape(spec)} · {secs:.1f}s</small></h4>"
            f"<p style='font-size:18px;line-height:1.6;margin:0'>{words_html(tr)}</p>"
        )
        yield rows, "".join(cards)


def build() -> gr.Blocks:
    choices = [(f"{name} — {NOTES.get(name, spec)}", name) for name, spec in settings.compare_engines if ready(spec)]
    missing = [name for name, spec in settings.compare_engines if not ready(spec)]
    with gr.Blocks(title="So sánh STT") as demo:
        gr.Markdown(
            "## So sánh STT — Talkwise\n"
            "Ghi âm hoặc tải file lên, chọn engine rồi bấm **Chạy**. Các engine chạy lần lượt; "
            "lần đầu mỗi engine phải tải model nên sẽ lâu hơn. Engine chỉ tiếng Anh luôn được gửi `en`."
            + (f"\n\n⚠️ Chưa có model: {', '.join(missing)} (chạy `scripts/convert_phowhisper.sh`)." if missing else "")
        )
        with gr.Row():
            with gr.Column():
                audio = gr.Audio(sources=["microphone", "upload"], type="filepath", label="Audio")
                language = gr.Radio([("Tự nhận diện", "auto"), ("Tiếng Anh", "en"), ("Tiếng Việt", "vi")], value="auto", label="Ngôn ngữ gửi đi")
            with gr.Column():
                picked = gr.CheckboxGroup(choices, value=[c[1] for c in choices], label="Engine")
                reference = gr.Textbox(label="Câu bạn thật sự nói (không bắt buộc, để tính WER)", lines=2)
                run = gr.Button("Chạy", variant="primary")
        table = gr.Dataframe(
            headers=["engine", "gửi language", "giây", "nhận diện", "WER", "transcript"],
            label="Kết quả", wrap=True, interactive=False,
        )
        detail = gr.HTML(label="Chi tiết từng từ (gạch chân: vàng < 80%, đỏ < 50% độ tin cậy; rê chuột để xem)")
        run.click(compare, [audio, language, picked, reference], [table, detail])
    return demo


def main() -> None:
    p = argparse.ArgumentParser(description="Gradio page comparing STT engines")
    p.add_argument("--share", action="store_true", help="also create a public https link (Kaggle, Colab)")
    p.add_argument("--preload", action="store_true", help="load every model before serving, so the first click is fast")
    p.add_argument("--port", type=int, default=7860)
    a = p.parse_args()
    if a.preload:
        for name, spec in settings.compare_engines:
            if ready(spec):
                t0 = time.perf_counter()
                backends.get(spec).load()
                print(f"loaded {name} in {time.perf_counter() - t0:.0f}s", flush=True)
    password = os.environ.get("UI_PASSWORD")
    if a.share and not password:
        print("Warning: the share link is public and has no login. Set UI_PASSWORD to require one.", flush=True)
    build().queue().launch(share=a.share, server_port=a.port, auth=("talkwise", password) if password else None)


if __name__ == "__main__":
    main()
