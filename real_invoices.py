"""Prepare the real-invoice test set (the headline number), locally.

    python real_invoices.py text      data/real      # PDFs -> .txt with pdftotext -layout
    python real_invoices.py template  data/real      # one <name>.label.json per .txt, all values null
    #   ... label each .label.json by hand, reading the .txt (see README: labelling rules) ...
    python real_invoices.py check     data/real      # validate labels, write data/test_real.jsonl

Rules
- Mask personal data (names of individuals, phone numbers, addresses of private persons) in the .txt
  BEFORE labelling, and label the masked text. Keep written permission for any client invoice.
- Label what is printed, following the schema rules in the plan (section 2). Do not pre-fill labels with the
  fine-tuned model: it anchors the labeller and inflates the headline number.
- Everything stays on this machine. Never upload these files to cloud notebooks or APIs.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys

from gst.gstin import is_valid_gstin
from gst.parsing import parse_date
from gst.schema import FIELDS, ITEM_FIELDS, MONEY_FIELDS, canonical, empty_invoice
from gst.states import canonical_state
from gst.validate import check_invoice


def cmd_text(folder: str) -> None:
    exe = shutil.which("pdftotext")
    if not exe:
        sys.exit("pdftotext not found (install poppler; Git for Windows ships one in mingw64/bin)")
    pdfs = sorted(glob.glob(os.path.join(folder, "*.pdf")))
    for p in pdfs:
        out = p[:-4] + ".txt"
        if os.path.exists(out):
            print(f"[keep] {out}")
            continue
        subprocess.run([exe, "-layout", "-enc", "UTF-8", p, out], check=True)
        with open(out, encoding="utf-8", errors="replace") as f:
            n = len(f.read().strip())
        print(f"[text] {out} ({n} chars){'  <- empty: scanned PDF, needs OCR' if n < 50 else ''}")
    others = [f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".jpeg", ".png", ".tif", ".tiff"))]
    if others:
        print(f"{len(others)} image file(s) skipped: run OCR (e.g. Tesseract / PaddleOCR) and save as .txt")


def cmd_template(folder: str) -> None:
    for t in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        lab = t[:-4] + ".label.json"
        if os.path.exists(lab):
            continue
        with open(lab, "w", encoding="utf-8") as f:
            json.dump(empty_invoice(), f, ensure_ascii=False, indent=2)
        print(f"[template] {lab}")


def _squash(s: str) -> str:
    return re.sub(r"\s+", " ", s)


def validate_label(lab: dict, text: str) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    missing = [f for f in FIELDS if f not in lab]
    extra = [f for f in lab if f not in FIELDS]
    if missing:
        errors.append(f"missing keys: {missing}")
    if extra:
        errors.append(f"unknown keys: {extra}")
    d = lab.get("invoice_date")
    if d is not None and parse_date(d) != d:
        errors.append(f"invoice_date must be YYYY-MM-DD, got {d!r}")
    for f in MONEY_FIELDS:
        if lab.get(f) is not None and not isinstance(lab[f], (int, float)):
            errors.append(f"{f} must be a number, got {lab[f]!r}")
    for f in ("cgst", "sgst", "igst"):
        if lab.get(f) is None:
            warnings.append(f"{f} is null; use 0.0 when the tax does not apply")
    pos = lab.get("place_of_supply")
    if pos is not None and canonical_state(pos) != pos:
        errors.append(f"place_of_supply should be the state name, e.g. {canonical_state(pos)!r}, got {pos!r}")
    items = lab.get("line_items") or []
    if not items:
        errors.append("no line_items")
    for i, it in enumerate(items):
        if set(it) != set(ITEM_FIELDS):
            errors.append(f"line {i + 1}: keys must be {ITEM_FIELDS}")
            continue
        for k in ("quantity", "rate", "gst_rate", "amount"):
            if it[k] is not None and not isinstance(it[k], (int, float)):
                errors.append(f"line {i + 1}: {k} must be a number, got {it[k]!r}")
        if it.get("hsn") is not None and not isinstance(it["hsn"], str):
            errors.append(f"line {i + 1}: hsn must be a string (keep leading zeros)")
    flat = _squash(text).upper()
    for f in ("invoice_number", "seller_gstin", "buyer_gstin"):
        v = lab.get(f)
        if isinstance(v, str) and _squash(v).upper() not in flat:
            warnings.append(f"{f} {v!r} does not appear verbatim in the text (typo?)")
    for f in ("seller_gstin", "buyer_gstin"):
        v = lab.get(f)
        if isinstance(v, str) and not is_valid_gstin(v):
            warnings.append(f"{f} {v!r} fails the GSTIN checksum (misprint on the invoice, or a typo?)")
    if not errors:
        for c in check_invoice(canonical(lab), text):
            if c.status == "fail":
                warnings.append(f"business rule '{c.label}' fails: {c.detail} (label error, or a real invoice error?)")
    return errors, warnings


def cmd_check(folder: str, out: str) -> None:
    rows, n_err = [], 0
    for lab_path in sorted(glob.glob(os.path.join(folder, "*.label.json"))):
        txt_path = lab_path[: -len(".label.json")] + ".txt"
        name = os.path.basename(txt_path)[:-4]
        if not os.path.exists(txt_path):
            print(f"[error] {name}: no matching .txt")
            n_err += 1
            continue
        with open(txt_path, encoding="utf-8", errors="replace") as f:
            text = f.read()
        with open(lab_path, encoding="utf-8") as f:
            try:
                lab = json.load(f)
            except json.JSONDecodeError as e:
                print(f"[error] {name}: invalid JSON: {e}")
                n_err += 1
                continue
        if all(lab.get(k) is None for k in ("invoice_number", "seller_gstin", "total_amount")):
            print(f"[todo]  {name}: not labelled yet")
            continue
        errors, warnings = validate_label(lab, text)
        for e in errors:
            print(f"[error] {name}: {e}")
        for w in warnings:
            print(f"[warn]  {name}: {w}")
        if errors:
            n_err += 1
            continue
        target = canonical(lab)
        rows.append({"id": f"real-{name}", "split": "test_real", "style": "real", "layout": "real",
                     "seen_layout": False, "n_items": len(target["line_items"]), "text": text, "target": target})
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"\n{len(rows)} labelled invoices written to {out}; {n_err} with errors (fix and re-run)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["text", "template", "check"])
    ap.add_argument("folder", nargs="?", default="data/real")
    ap.add_argument("--out", default="data/test_real.jsonl")
    args = ap.parse_args()
    os.makedirs(args.folder, exist_ok=True)
    {"text": lambda: cmd_text(args.folder), "template": lambda: cmd_template(args.folder),
     "check": lambda: cmd_check(args.folder, args.out)}[args.command]()


if __name__ == "__main__":
    main()
