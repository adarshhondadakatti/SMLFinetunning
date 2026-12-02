"""Live side-by-side demo: base model vs fine-tuned model on the same invoice (plan section 10).

    python demo_app.py --finetuned outputs/gemma3-270m-gst
    python demo_app.py --finetuned outputs/gemma3-270m-gst --device cpu     # "runs on a laptop"

Runs on 127.0.0.1 only (no public share link): client invoices never leave this machine.
"""
from __future__ import annotations

import argparse
import html
import json
import os
import random
import shutil
import subprocess
import time

import gradio as gr
import torch

from gst.generator import HELD_OUT_LAYOUTS, TRAIN_LAYOUTS, make_example, sample_layout
from gst.metrics import field_equal, item_field_equal
from gst.modeling import chat_prompt, generate, load_model, load_tokenizer, pick_dtype
from gst.parsing import parse_and_normalise
from gst.pools import EntityPools
from gst.schema import ITEM_FIELDS, SCALAR_FIELDS
from gst.validate import auto_approved, check_invoice

STYLE = """
<style>
.gst-panel{font:14px/1.45 system-ui,sans-serif}
.gst-panel table{border-collapse:collapse;width:100%;margin:6px 0 10px}
.gst-panel td,.gst-panel th{border-bottom:1px solid rgba(128,128,128,.25);padding:4px 6px;text-align:left;vertical-align:top}
.gst-panel th{font-size:12px;opacity:.7}
.gst-panel pre{white-space:pre-wrap;word-break:break-word;font-size:12px;max-height:260px;overflow:auto;
background:rgba(128,128,128,.12);padding:8px;border-radius:6px}
</style>
"""
# Badge colours are inline (Gradio's theme overrides class-based text colours). Solid fills with white text
# keep >= 4.5:1 contrast in both light and dark themes.
_FILL = {"ok": "#15803d", "no": "#b91c1c", "skip": "#6b7280"}


def _pill(kind: str, text: str, tip: str = "", big: bool = False) -> str:
    size = "font-size:16px;padding:6px 12px;border-radius:8px;margin:4px 0 8px" if big else \
        "font-size:12px;padding:2px 9px;border-radius:999px;margin:2px 3px 2px 0"
    title = f" title='{_e(tip)}'" if tip else ""
    return (f"<span{title} style='display:inline-block;{size};font-weight:700;background:{_FILL[kind]} !important;"
            f"color:#ffffff !important'>{text}</span>")


def _mark(good: bool, text: str) -> str:
    return f"<span style='font-weight:700;color:{'#16a34a' if good else '#dc2626'} !important'>{text}</span>"


def _e(x) -> str:
    return html.escape("null" if x is None else str(x))


def panel(title: str, raw: str, seconds: float, n_tokens: int, gold: dict | None, text: str | None = None) -> str:
    pred, info = parse_and_normalise(raw)
    checks = check_invoice(pred, text)
    ok = auto_approved(checks)
    out = [STYLE, "<div class='gst-panel'>",
           f"<div><b>{_e(title)}</b> · {seconds:.2f} s · {n_tokens} tokens</div>"]
    if pred is None:
        out.append(f"<div>{_pill('no', 'No usable JSON', big=True)}</div>")
    else:
        out.append(f"<div>{_pill('ok', '✔ Auto-approved', big=True) if ok else _pill('no', '⚑ Flag for human review', big=True)}</div>")
    pills = []
    for c in checks:
        kind = {"pass": "ok", "fail": "no"}.get(c.status, "skip")
        mark = {"pass": "✓", "fail": "✗"}.get(c.status, "–")
        pills.append(_pill(kind, f"{mark} {_e(c.label)}", c.detail))
    out.append("<div>" + "".join(pills) + "</div>")
    failed = [c for c in checks if c.status == "fail" and c.detail]
    if failed and pred is not None:
        out.append("<div style='font-size:12px;opacity:.8'>" +
                   "<br>".join(f"{_e(c.label)}: {_e(c.detail)}" for c in failed) + "</div>")
    if pred is not None:
        n_ok = n_all = 0
        rows = []
        for f in SCALAR_FIELDS:
            mark = ""
            if gold is not None:
                good = field_equal(f, pred.get(f), gold.get(f))
                n_ok += good
                n_all += 1
                mark = _mark(good, "✓" if good else "✗")
                if not good:
                    mark += f" <span style='opacity:.7'>expected {_e(gold.get(f))}</span>"
            rows.append(f"<tr><td><code>{f}</code></td><td>{_e(pred.get(f))}</td><td>{mark}</td></tr>")
        if gold is not None:
            out.append(f"<div>Fields correct: <b>{n_ok}/{n_all}</b></div>")
        out.append("<table><tr><th>Field</th><th>Extracted</th><th></th></tr>" + "".join(rows) + "</table>")
        items = pred.get("line_items") or []
        gitems = (gold or {}).get("line_items") or []
        head = "".join(f"<th>{k}</th>" for k in ITEM_FIELDS) + ("<th></th>" if gold else "")
        irows = []
        for i in range(max(len(items), len(gitems) if gold else 0)):
            p = items[i] if i < len(items) else {}
            g = gitems[i] if gold and i < len(gitems) else None
            cells = "".join(f"<td>{_e(p.get(k))}</td>" for k in ITEM_FIELDS)
            mark = ""
            if gold is not None:
                good = g is not None and bool(p) and all(item_field_equal(k, p.get(k), g.get(k)) for k in ITEM_FIELDS)
                mark = f"<td>{_mark(good, '✓' if good else ('missing' if not p else ('extra' if g is None else '✗')))}</td>"
            irows.append(f"<tr>{cells}{mark}</tr>")
        out.append(f"<div>Line items: {len(items)}" + (f" (expected {len(gitems)})" if gold else "") + "</div>")
        out.append(f"<table><tr>{head}</tr>{''.join(irows)}</table>")
    out.append(f"<details><summary>Raw model output</summary><pre>{_e(raw)}</pre></details></div>")
    return "".join(out)


class Demo:
    def __init__(self, args):
        self.args = args
        dtype = pick_dtype(args.device)
        print(f"loading base {args.base} and fine-tuned {args.finetuned} on {args.device}")
        self.base_tok = load_tokenizer(args.base)
        self.base = load_model(args.base, args.device, dtype=dtype)
        self.ft_tok = load_tokenizer(args.finetuned)
        self.ft = load_model(args.finetuned, args.device, dtype=dtype)
        self.pools = EntityPools("test")  # entities never seen in training

    def new_invoice(self, kind: str):
        rng = random.Random(time.time_ns())
        layouts = HELD_OUT_LAYOUTS if "unseen" in kind.lower() else TRAIN_LAYOUTS
        ex = make_example(rng, self.pools, sample_layout(rng, layouts))
        # the answer key is stored with the exact text it belongs to; any edit to the text disables it
        key = {"text": ex["text"], "target": ex["target"]}
        return ex["text"], key, f"Generated: {ex['layout']} ({ex['n_items']} line items, test entities)"

    def _run(self, model, tok, text, cap):
        prompt = chat_prompt(tok, text)
        t0 = time.perf_counter()
        r = generate(model, tok, [prompt], [cap], batch_size=1)[0]
        return r["raw"], time.perf_counter() - t0, r["n_tokens"]

    def extract(self, text: str, key):
        if not text or not text.strip():
            return "<i>Paste or generate an invoice first.</i>", ""
        gold = key["target"] if isinstance(key, dict) and key.get("text") == text else None
        raw_b, sb, nb = self._run(self.base, self.base_tok, text, self.args.base_cap)
        raw_f, sf, nf = self._run(self.ft, self.ft_tok, text, self.args.ft_cap)
        return (panel("Base model (same prompt)", raw_b, sb, nb, gold, text),
                panel("Fine-tuned model", raw_f, sf, nf, gold, text))


def file_to_text(file) -> tuple[str, None, str]:
    if file is None:
        return "", None, ""
    path = file if isinstance(file, str) else getattr(file, "name", str(file))
    if path.lower().endswith(".pdf"):
        exe = shutil.which("pdftotext")
        if not exe:
            return "", None, "pdftotext not found: install poppler, or paste the text instead"
        res = subprocess.run([exe, "-layout", path, "-"], capture_output=True, text=True, encoding="utf-8")
        text = res.stdout
        note = "Text extracted with pdftotext (digital PDF). Scanned PDFs need OCR first."
        if not text.strip():
            note = "No text layer found: this looks like a scanned PDF. Run OCR first."
        return text, None, note
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read(), None, "Loaded text file"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="google/gemma-3-270m-it")
    ap.add_argument("--finetuned", default="outputs/gemma3-270m-gst")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--base_cap", type=int, default=1024, help="max new tokens for the base model (it rambles)")
    ap.add_argument("--ft_cap", type=int, default=4096)
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    demo = Demo(args)

    with gr.Blocks(title="GST Invoice Extraction") as ui:
        gr.Markdown("## GST invoice → JSON: base model vs fine-tuned model\n"
                    "Same 270M model, same prompt, same invoice. Checks: GSTIN checksum, tax type, line items, "
                    "tax and total arithmetic. Anything that fails a check goes to a human.")
        gold = gr.State(None)
        with gr.Row():
            with gr.Column(scale=1):
                kind = gr.Radio(["New invoice (seen layout)", "New invoice (unseen layout)"],
                                value="New invoice (seen layout)", label="Generate")
                gen_btn = gr.Button("Generate a new unseen invoice")
                upload = gr.File(label="…or load a PDF / text file", file_types=[".pdf", ".txt"])
                note = gr.Markdown("")
                text = gr.Textbox(label="Invoice text (editable; any edit turns off the answer key)", lines=26)
                run_btn = gr.Button("Extract", variant="primary")
            with gr.Column(scale=1):
                base_out = gr.HTML()
            with gr.Column(scale=1):
                ft_out = gr.HTML()
        gen_btn.click(demo.new_invoice, inputs=kind, outputs=[text, gold, note])
        upload.change(file_to_text, inputs=upload, outputs=[text, gold, note])
        run_btn.click(demo.extract, inputs=[text, gold], outputs=[base_out, ft_out])
    ui.launch(server_name="127.0.0.1", server_port=args.port, share=False)


if __name__ == "__main__":
    main()
