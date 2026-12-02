"""Field matching and aggregate metrics (plan section 8).

Matching rules
- names / descriptions: case-, whitespace- and punctuation-insensitive (Pvt. Ltd. = Pvt Ltd)
- invoice number: case- and whitespace-insensitive, punctuation kept (INV/24-25/1 != INV-24-25-1)
- GSTIN: exact (after upper-casing)
- place of supply: same canonical state
- money: equal after rounding to 2 decimals
- line items: compared in order; missing or extra items count as wrong
- null: a gold null is matched only by a null (or missing) prediction; inventing a value is a false fill
"""
from __future__ import annotations

import re
from collections import defaultdict

from .schema import ITEM_FIELDS, MONEY_FIELDS, SCALAR_FIELDS
from .states import canonical_state


def norm_name(s) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s).casefold())


def norm_number_id(s) -> str:
    return re.sub(r"\s+", "", str(s)).upper()


def _num_eq(a, b, places: int = 2) -> bool:
    try:
        return abs(round(float(a), places) - round(float(b), places)) < 0.5 * 10 ** -places
    except (TypeError, ValueError):
        return False


def field_equal(field: str, pred, gold) -> bool:
    if gold is None:
        return pred is None
    if pred is None:
        return False
    if field == "invoice_number":
        return norm_number_id(pred) == norm_number_id(gold)
    if field == "invoice_date":
        return str(pred) == str(gold)
    if field in ("seller_name", "buyer_name"):
        return norm_name(pred) == norm_name(gold)
    if field in ("seller_gstin", "buyer_gstin"):
        return str(pred).replace(" ", "").upper() == str(gold).upper()
    if field == "place_of_supply":
        return canonical_state(pred) is not None and canonical_state(pred) == canonical_state(gold)
    if field in MONEY_FIELDS:
        return _num_eq(pred, gold)
    return pred == gold


def item_field_equal(field: str, pred, gold) -> bool:
    if gold is None:
        return pred is None
    if pred is None:
        return False
    if field == "description":
        return norm_name(pred) == norm_name(gold)
    if field == "hsn":
        return str(pred).strip() == str(gold).strip()
    if field == "quantity":
        return _num_eq(pred, gold, 3)
    if field == "gst_rate":
        return _num_eq(pred, gold, 2)
    return _num_eq(pred, gold)  # rate, amount


def score_example(pred: dict | None, gold: dict) -> dict:
    """Compare a normalised prediction with the gold target."""
    gitems = gold.get("line_items") or []
    res = {
        "usable": pred is not None,
        "fields": {},
        "items": {"n_gold": len(gitems), "n_pred": 0, "n_correct": 0,
                  "sub": {k: 0 for k in ITEM_FIELDS}},
        "absent": 0,
        "false_fill": 0,
    }
    # absent fields in the gold (denominator of the false-fill rate)
    res["absent"] = sum(1 for f in SCALAR_FIELDS if gold.get(f) is None) + \
        sum(1 for it in gitems if it.get("hsn") is None)
    if pred is None:
        res["fields"] = {f: False for f in SCALAR_FIELDS + ["line_items"]}
        res["all_correct"] = False
        return res
    for f in SCALAR_FIELDS:
        ok = field_equal(f, pred.get(f), gold.get(f))
        res["fields"][f] = ok
        if gold.get(f) is None and pred.get(f) is not None:
            res["false_fill"] += 1
    pitems = pred.get("line_items") or []
    res["items"]["n_pred"] = len(pitems)
    n_correct = 0
    for i, g in enumerate(gitems):
        p = pitems[i] if i < len(pitems) else None
        if p is None:
            continue
        sub = {k: item_field_equal(k, p.get(k), g.get(k)) for k in ITEM_FIELDS}
        for k, ok in sub.items():
            res["items"]["sub"][k] += int(ok)
        if all(sub.values()):
            n_correct += 1
        if g.get("hsn") is None and p.get("hsn") is not None:
            res["false_fill"] += 1
    res["items"]["n_correct"] = n_correct
    res["fields"]["line_items"] = n_correct == len(gitems) == len(pitems)
    res["all_correct"] = all(res["fields"].values())
    return res


def _pct(a, b):
    return round(100.0 * a / b, 2) if b else None


def aggregate(records: list[dict]) -> dict:
    """records: [{"score": score_example(...), "auto_approved": bool, "latency": float|None, ...}]"""
    n = len(records)
    if n == 0:
        return {"n": 0}
    scores = [r["score"] for r in records]
    fields = SCALAR_FIELDS + ["line_items"]
    field_acc = {f: _pct(sum(s["fields"][f] for s in scores), n) for f in fields}
    n_gold_items = sum(s["items"]["n_gold"] for s in scores)
    denom_items = sum(max(s["items"]["n_gold"], s["items"]["n_pred"]) for s in scores)
    usable = [s for s in scores if s["usable"]]
    absent = sum(s["absent"] for s in usable)
    auto = [r for r in records if r.get("auto_approved")]
    out = {
        "n": n,
        "usable_json": _pct(len(usable), n),
        "field_accuracy": field_acc,
        "mean_field_accuracy": round(sum(v for v in field_acc.values()) / len(field_acc), 2),
        "line_item_accuracy": _pct(sum(s["items"]["n_correct"] for s in scores), denom_items),
        "line_item_field_accuracy": {
            k: _pct(sum(s["items"]["sub"][k] for s in scores), n_gold_items) for k in ITEM_FIELDS
        },
        "fully_correct": _pct(sum(s["all_correct"] for s in scores), n),
        "false_fill_rate": _pct(sum(s["false_fill"] for s in usable), absent),
        "absent_fields": absent,
        "straight_through": _pct(len(auto), n),
        "accuracy_among_auto": _pct(sum(r["score"]["all_correct"] for r in auto), len(auto)),
        "errors_through": _pct(sum(not r["score"]["all_correct"] for r in auto), n),
    }
    lat = [r["latency"] for r in records if r.get("latency") is not None]
    if lat:
        out["seconds_per_invoice"] = round(sum(lat) / len(lat), 4)
    return out


def item_bucket(n: int) -> str:
    if n <= 1:
        return "1"
    if n <= 5:
        return "2-5"
    if n <= 10:
        return "6-10"
    if n <= 19:
        return "11-19"
    return "20+"


BUCKET_ORDER = ["1", "2-5", "6-10", "11-19", "20+"]


def breakdown(records: list[dict], key) -> dict:
    groups = defaultdict(list)
    for r in records:
        groups[key(r)].append(r)
    return {k: aggregate(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
