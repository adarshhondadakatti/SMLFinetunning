"""Static, self-contained HTML report built from results/results.json (plan sections 8 and 10).

Order follows the presentation script: real-invoice result first, then per-field and per-style tables,
then the straight-through rate, speed, and randomly picked side-by-side examples.
"""
from __future__ import annotations

import datetime as dt
import html
import json

from .metrics import BUCKET_ORDER
from .schema import ITEM_FIELDS, SCALAR_FIELDS
from .validate import CHECK_LABELS

SPLIT_LABELS = {
    "test_real": "Real invoices",
    "test": "Synthetic, seen layouts",
    "test_unseen": "Synthetic, unseen layouts",
    "test_ocr": "Synthetic, OCR stress",
}
SPLIT_ORDER = ["test_real", "test", "test_unseen", "test_ocr"]

CSS = """
:root{--bg:#f7f7f5;--card:#fff;--ink:#1d1d1b;--muted:#6b6b66;--line:#e3e2dc;--good:#1f7a4d;--good-bg:#e3f3ea;
--bad:#b4372f;--bad-bg:#f9e5e3;--warn:#8a6a00;--warn-bg:#fbf1d0;--accent:#2f5d8a;--bar:#2f5d8a;--code:#f1f0ec}
@media (prefers-color-scheme:dark){:root{--bg:#161615;--card:#1f1f1d;--ink:#ecebe6;--muted:#a3a29b;--line:#34332f;
--good:#6fcf97;--good-bg:#183326;--bad:#f08a80;--bad-bg:#3a1f1c;--warn:#e6c35c;--warn-bg:#352d12;--accent:#8db4dc;
--bar:#8db4dc;--code:#2a2a27}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1180px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 12px}h3{font-size:16px;margin:24px 0 8px}
.sub{color:var(--muted);margin:0 0 24px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
.card .v{font-size:32px;font-weight:650;font-variant-numeric:tabular-nums}
.card .k{color:var(--muted);font-size:13px}.card .d{font-size:13px;margin-top:4px}
.note{background:var(--warn-bg);color:var(--warn);border-radius:8px;padding:10px 14px;margin:12px 0}
.wrap{overflow-x:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{font-size:12px;color:var(--muted);font-weight:600}
tr:last-child td{border-bottom:none}
.cellbar{display:inline-block;height:6px;border-radius:3px;background:var(--bar);vertical-align:middle;
margin-left:6px;opacity:.75}
.good{color:var(--good)}.bad{color:var(--bad)}.muted{color:var(--muted)}
.ex{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px;margin:16px 0}
.ex .cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}
pre{background:var(--code);border-radius:8px;padding:10px;font-size:12px;line-height:1.4;max-height:360px;
overflow:auto;white-space:pre-wrap;word-break:break-word;margin:0}
.pill{display:inline-block;border-radius:999px;padding:1px 8px;font-size:12px;margin:2px 2px 0 0}
.pill.ok{background:var(--good-bg);color:var(--good)}.pill.no{background:var(--bad-bg);color:var(--bad)}
.pill.skip{background:var(--code);color:var(--muted)}
footer{color:var(--muted);font-size:13px;margin-top:48px}
"""


def _e(s) -> str:
    return html.escape(str(s))


def _fmt(v, suffix="%") -> str:
    if v is None:
        return '<span class="muted">–</span>'
    return f"{v:.1f}{suffix}"


def _bar(v) -> str:
    if v is None:
        return ""
    return f'<span class="cellbar" style="width:{max(2, int(v * 0.6))}px"></span>'


def _table(headers, rows, left: int = 1) -> str:
    """left: number of leading text columns to left-align."""
    def td(i, c, tag):
        style = " style='text-align:left'" if i < left else ""
        return f"<{tag}{style}>{c}</{tag}>"
    th = "".join(td(i, h, "th") for i, h in enumerate(headers))
    trs = "".join("<tr>" + "".join(td(i, c, "td") for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="wrap"><table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table></div>'


def build_report(results: dict) -> str:
    meta = results.get("meta", {})
    systems = results.get("systems", [])
    labels = results.get("system_labels", {s: s for s in systems})
    res = results.get("results", {})
    splits = [s for s in SPLIT_ORDER if s in res] + [s for s in res if s not in SPLIT_ORDER]
    ft = next((s for s in systems if s.startswith("finetuned")), systems[-1] if systems else None)
    base = next((s for s in systems if s == "base_zero_shot"), systems[0] if systems else None)
    parts = [f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
             f"<meta name='viewport' content='width=device-width,initial-scale=1'>"
             f"<title>GST Extraction Results</title><style>{CSS}</style></head><body><main>"]
    parts.append("<h1>GST invoice extraction: base vs fine-tuned</h1>")
    parts.append(f"<p class='sub'>Model {_e(meta.get('base_model', ''))} · fine-tuned checkpoint "
                 f"{_e(meta.get('finetuned', ''))} · generated {_e(meta.get('created', ''))}</p>")

    # --- headline -----------------------------------------------------------------------------------
    head_split = "test_real" if "test_real" in res else ("test" if "test" in res else (splits[0] if splits else None))
    if head_split and ft in res.get(head_split, {}):
        o_ft = res[head_split][ft]["overall"]
        o_b = res[head_split].get(base, {}).get("overall", {}) if base else {}
        parts.append(f"<h2>Headline: {_e(SPLIT_LABELS.get(head_split, head_split))} "
                     f"<span class='muted'>({o_ft['n']} invoices)</span></h2>")
        if head_split != "test_real":
            parts.append("<div class='note'>No real-invoice set was evaluated. The plan requires the headline "
                         "to come from 50–100 real, masked invoices (data/test_real.jsonl) before the client "
                         "meeting.</div>")
        cards = [
            ("Invoices 100% correct", o_ft.get("fully_correct"), o_b.get("fully_correct")),
            ("Field accuracy (mean)", o_ft.get("mean_field_accuracy"), o_b.get("mean_field_accuracy")),
            ("Straight-through (auto-approved)", o_ft.get("straight_through"), o_b.get("straight_through")),
            ("Accuracy among auto-approved", o_ft.get("accuracy_among_auto"), o_b.get("accuracy_among_auto")),
        ]
        parts.append("<div class='cards'>")
        for k, v, b in cards:
            parts.append(f"<div class='card'><div class='k'>{_e(k)}</div><div class='v'>{_fmt(v)}</div>"
                         f"<div class='d muted'>base model: {_fmt(b)}</div></div>")
        parts.append("</div>")

    # --- overview -----------------------------------------------------------------------------------
    parts.append("<h2>All test sets</h2>")
    hdr = ["Test set", "System", "n", "Usable JSON", "Field acc.", "Line-item acc.", "100% correct",
           "False fill", "Straight-through", "Acc. among auto", "Errors through"]
    rows = []
    for sp in splits:
        for sy in systems:
            if sy not in res[sp]:
                continue
            o = res[sp][sy]["overall"]
            rows.append([_e(SPLIT_LABELS.get(sp, sp)), _e(labels.get(sy, sy)), o["n"],
                         _fmt(o.get("usable_json")), _fmt(o.get("mean_field_accuracy")) + _bar(o.get("mean_field_accuracy")),
                         _fmt(o.get("line_item_accuracy")), _fmt(o.get("fully_correct")) + _bar(o.get("fully_correct")),
                         _fmt(o.get("false_fill_rate")), _fmt(o.get("straight_through")),
                         _fmt(o.get("accuracy_among_auto")), _fmt(o.get("errors_through"))])
    parts.append(_table(hdr, rows, left=2))
    parts.append("<p class='muted'>False fill: share of fields absent from the invoice for which the model "
                 "invented a value. Errors through: auto-approved invoices that were not fully correct, as a "
                 "share of all invoices.</p>")

    # --- per field ----------------------------------------------------------------------------------
    for sp in [s for s in ("test_real", "test") if s in res]:
        parts.append(f"<h2>Accuracy per field: {_e(SPLIT_LABELS.get(sp, sp))}</h2>")
        hdr = ["Field"] + [_e(labels.get(s, s)) for s in systems if s in res[sp]]
        rows = []
        for f in SCALAR_FIELDS + ["line_items"]:
            row = [f"<code>{f}</code>"]
            for sy in systems:
                if sy in res[sp]:
                    v = res[sp][sy]["overall"]["field_accuracy"].get(f)
                    row.append(_fmt(v) + _bar(v))
            rows.append(row)
        for k in ITEM_FIELDS:
            row = [f"<code>line_items[].{k}</code>"]
            for sy in systems:
                if sy in res[sp]:
                    v = res[sp][sy]["overall"]["line_item_field_accuracy"].get(k)
                    row.append(_fmt(v) + _bar(v))
            rows.append(row)
        parts.append(_table(hdr, rows))

    # --- by style / layout --------------------------------------------------------------------------
    for key, title in (("by_style", "document style"), ("by_layout", "layout family")):
        parts.append(f"<h2>By {title}</h2>")
        hdr = ["Test set", title.capitalize(), "n"] + [f"{_e(labels.get(s, s))}<br>100% correct" for s in (base, ft) if s] + \
              [f"{_e(labels.get(ft, ft))}<br>field acc."]
        rows = []
        for sp in [s for s in ("test", "test_unseen", "test_ocr") if s in res]:
            groups = res[sp].get(ft, {}).get(key, {})
            for g, o in groups.items():
                b = res[sp].get(base, {}).get(key, {}).get(g, {}) if base else {}
                rows.append([_e(SPLIT_LABELS.get(sp, sp)), _e(g), o["n"], _fmt(b.get("fully_correct")),
                             _fmt(o.get("fully_correct")) + _bar(o.get("fully_correct")),
                             _fmt(o.get("mean_field_accuracy"))])
        parts.append(_table(hdr, rows, left=2))
    parts.append("<p class='muted'>Unseen layouts were held out of training entirely. A gap between seen and "
                 "unseen layouts is the reason to retrain on a client's own invoice formats.</p>")

    # --- by line-item count -------------------------------------------------------------------------
    parts.append("<h2>By number of line items</h2>")
    hdr = ["Test set", "Line items", "n", f"{_e(labels.get(base, base))}<br>100% correct",
           f"{_e(labels.get(ft, ft))}<br>100% correct", f"{_e(labels.get(ft, ft))}<br>line-item acc."]
    rows = []
    for sp in [s for s in ("test", "test_unseen", "test_real") if s in res]:
        groups = res[sp].get(ft, {}).get("by_items", {})
        for g in BUCKET_ORDER:
            if g in groups:
                o = groups[g]
                b = res[sp].get(base, {}).get("by_items", {}).get(g, {}) if base else {}
                rows.append([_e(SPLIT_LABELS.get(sp, sp)), g, o["n"], _fmt(b.get("fully_correct")),
                             _fmt(o.get("fully_correct")), _fmt(o.get("line_item_accuracy"))])
    parts.append(_table(hdr, rows, left=2))

    # --- checks -------------------------------------------------------------------------------------
    chk = results.get("check_failures", {})
    if chk:
        parts.append("<h2>Why invoices were flagged</h2>")
        hdr = ["Test set", "System"] + [_e(v) for v in CHECK_LABELS.values()]
        rows = []
        for sp in splits:
            for sy in systems:
                c = chk.get(sp, {}).get(sy)
                if c:
                    rows.append([_e(SPLIT_LABELS.get(sp, sp)), _e(labels.get(sy, sy))] +
                                [_fmt(c.get(k)) for k in CHECK_LABELS])
        parts.append(_table(hdr, rows, left=2))
        parts.append("<p class='muted'>Share of invoices failing each business-rule check.</p>")

    # --- speed --------------------------------------------------------------------------------------
    speed = results.get("speed", {})
    if speed:
        parts.append("<h2>Speed (seconds per invoice, batch size 1)</h2>")
        rows = []
        for dev, d in speed.items():
            for sy, v in d.items():
                rows.append([_e(dev), _e(labels.get(sy, sy)), f"{v.get('seconds_per_invoice', 0):.2f}",
                             f"{v.get('tokens_per_second', 0):.0f}", v.get("n", "")])
        parts.append(_table(["Device", "System", "Seconds / invoice", "Tokens / s", "n"], rows, left=2))

    # --- examples -----------------------------------------------------------------------------------
    exs = results.get("examples", [])
    if exs:
        parts.append("<h2>Side-by-side examples (picked at random, fixed seed)</h2>")
        for ex in exs:
            parts.append(f"<div class='ex'><h3>{_e(SPLIT_LABELS.get(ex['split'], ex['split']))} · "
                         f"{_e(ex.get('layout', ''))} · {_e(ex.get('id', ''))}</h3><div class='cols'>")
            parts.append(f"<div><div class='k muted'>Invoice text</div><pre>{_e(ex['text'])}</pre></div>")
            for sy, o in ex["outputs"].items():
                pills = "".join(
                    f"<span class='pill {'ok' if ok else 'no'}'>{'✓' if ok else '✗'} {_e(f)}</span>"
                    for f, ok in o.get("fields", {}).items())
                checks = "".join(
                    f"<span class='pill {'ok' if c['status'] == 'pass' else ('skip' if c['status'] == 'skip' else 'no')}'>"
                    f"{ {'pass': '✓', 'fail': '✗'}.get(c['status'], '–') } {_e(CHECK_LABELS.get(c['name'], c['name']))}</span>"
                    for c in o.get("checks", []))
                verdict = "Auto-approved" if o.get("auto_approved") else "Flagged for review"
                parts.append(f"<div><div class='k muted'>{_e(labels.get(sy, sy))} · "
                             f"<b class='{'good' if o.get('auto_approved') else 'bad'}'>{verdict}</b></div>"
                             f"<pre>{_e(o.get('raw', ''))}</pre><div>{pills}</div><div>{checks}</div></div>")
            parts.append(f"<div><div class='k muted'>Gold</div><pre>{_e(json.dumps(ex['gold'], ensure_ascii=False, indent=1))}</pre></div>")
            parts.append("</div></div>")

    parts.append(f"<footer>Generated by evaluate.py on {dt.date.today().isoformat()}. Greedy decoding, identical "
                 f"prompt for every system, per-invoice generation cap = 1.3 × gold tokens + 64. Only the numbers "
                 f"in this report were measured; nothing here is an estimate.</footer>")
    parts.append("</main></body></html>")
    return "".join(parts)


def write_report(results: dict, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_report(results))
