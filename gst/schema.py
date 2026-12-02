"""The output contract (plan section 2), canonical JSON and the extraction prompt.

The generator, training targets, evaluator and demo all import from here, so there is exactly one definition.
"""
from __future__ import annotations

import json
import math

FIELDS: list[str] = [
    "invoice_number",
    "invoice_date",
    "seller_name",
    "seller_gstin",
    "buyer_name",
    "buyer_gstin",
    "place_of_supply",
    "line_items",
    "taxable_value",
    "cgst",
    "sgst",
    "igst",
    "total_amount",
]
ITEM_FIELDS: list[str] = ["description", "hsn", "quantity", "rate", "gst_rate", "amount"]

SCALAR_FIELDS: list[str] = [f for f in FIELDS if f != "line_items"]
MONEY_FIELDS: list[str] = ["taxable_value", "cgst", "sgst", "igst", "total_amount"]
NAME_FIELDS: list[str] = ["seller_name", "buyer_name"]
GSTIN_FIELDS: list[str] = ["seller_gstin", "buyer_gstin"]
ITEM_NUMBER_FIELDS: list[str] = ["quantity", "rate", "gst_rate", "amount"]


def num(x):
    """JSON number: int-valued quantities/rates stay ints, everything else rounded to 2 decimals."""
    if x is None:
        return None
    x = float(x)
    if math.isfinite(x) and abs(x - round(x)) < 1e-9 and abs(x) < 1e15:
        return int(round(x))
    return round(x, 2)


def money(x):
    """Money is always a float rounded to 2 decimals (e.g. 24320.0)."""
    if x is None:
        return None
    return float(round(float(x) + 0.0, 2))


def canonical(inv: dict) -> dict:
    """Return a copy with the fixed key order and normalised number types."""
    out = {}
    for f in FIELDS:
        v = inv.get(f)
        if f == "line_items":
            items = []
            for it in v or []:
                items.append({
                    "description": it.get("description"),
                    "hsn": it.get("hsn"),
                    "quantity": num(it.get("quantity")),
                    "rate": money(it.get("rate")),
                    "gst_rate": num(it.get("gst_rate")),
                    "amount": money(it.get("amount")),
                })
            out[f] = items
        elif f in MONEY_FIELDS:
            out[f] = money(v)
        else:
            out[f] = v
    return out


def to_json(inv: dict) -> str:
    """Compact one-line JSON used as the training target."""
    return json.dumps(canonical(inv), ensure_ascii=False, separators=(",", ":"))


SCHEMA_TEXT = (
    '{"invoice_number": string, "invoice_date": "YYYY-MM-DD", "seller_name": string, '
    '"seller_gstin": string, "buyer_name": string|null, "buyer_gstin": string|null, '
    '"place_of_supply": string|null, "line_items": [{"description": string, "hsn": string|null, '
    '"quantity": number, "rate": number, "gst_rate": number, "amount": number}], '
    '"taxable_value": number, "cgst": number, "sgst": number, "igst": number, "total_amount": number}'
)

RULES_TEXT = """Rules:
- Money values are plain numbers in rupees: no commas, no currency symbols.
- cgst, sgst and igst are tax amounts in rupees, not rates. Use 0.0 for a tax that does not apply.
- line_items[].amount is the taxable amount of the line before tax, after any line discount.
- line_items[].gst_rate is the total GST rate of the line in percent (e.g. 18).
- total_amount is the final amount payable, after round-off.
- Dates on Indian invoices are day-first. Write invoice_date as YYYY-MM-DD.
- place_of_supply is the state name only, and only if the invoice prints a place of supply.
- If a value is not in the text, use null. Never guess.
- Output only the JSON, on one line."""


def build_prompt(text: str, shot: dict | None = None) -> str:
    """The extraction prompt. Identical for every model and baseline (plan section 8).

    shot: optional {"text": ..., "target": {...}} worked example for the one-shot baseline.
    """
    parts = [
        "Extract the data from the GST invoice below as JSON with exactly these keys, in this order:",
        SCHEMA_TEXT,
        "",
        RULES_TEXT,
        "",
    ]
    if shot is not None:
        parts += [
            "Example invoice:",
            "<<<",
            shot["text"].strip(),
            ">>>",
            "Example JSON:",
            to_json(shot["target"]),
            "",
        ]
    parts += ["Invoice:", "<<<", text.strip(), ">>>"]
    return "\n".join(parts)


def build_messages(text: str, shot: dict | None = None) -> list[dict]:
    """Chat messages for tokenizer.apply_chat_template. A single user turn: Gemma 3 has no system role."""
    return [{"role": "user", "content": build_prompt(text, shot)}]


def empty_invoice() -> dict:
    """A template with every key set to null (used for labelling real invoices)."""
    inv = {f: None for f in FIELDS}
    inv["line_items"] = [{k: None for k in ITEM_FIELDS}]
    return inv
