"""Lenient parsing of model outputs (plan section 8), applied identically to every model.

- JSON inside code fences or surrounded by chatter is accepted
- truncated JSON goes through a repair step (close strings / brackets, drop the dangling key)
- numbers with commas, ₹ / Rs / INR are accepted
- dates are parsed day-first (Indian 03/04/2025 = 3 April 2025)
"""
from __future__ import annotations

import datetime as dt
import json
import re

from .schema import FIELDS, ITEM_FIELDS, MONEY_FIELDS

_MONTHS = {m.lower(): i + 1 for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
     "November", "December"])}
_MONTHS.update({k[:3]: v for k, v in list(_MONTHS.items())})
_MONTHS["sept"] = 9

_NULLS = {"", "null", "none", "n/a", "na", "nil", "-", "not available", "not mentioned", "unknown"}


# --- locating and repairing JSON --------------------------------------------------------------------------
def extract_json_text(raw: str) -> tuple[str | None, bool]:
    """Return (candidate JSON text, complete?) from a raw model output."""
    if not raw:
        return None, False
    text = raw
    fence = re.search(r"```(?:json)?\s*(.*?)(```|$)", text, flags=re.S | re.I)
    if fence and "{" in fence.group(1):
        text = fence.group(1)
    start = text.find("{")
    if start < 0:
        return None, False
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)):
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
            if depth == 0:
                return text[start:i + 1], True
    return text[start:], False


def repair_json(s: str) -> str:
    """Best-effort repair of truncated JSON: close the open string, drop a dangling key, close brackets."""
    stack, in_str, esc = [], False, False
    out = []
    for ch in s:
        out.append(ch)
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch in "{[":
            stack.append("}" if ch == "{" else "]")
        elif ch in "}]" and stack:
            stack.pop()
    r = "".join(out)
    if in_str:
        r += '"'
    r = r.rstrip()
    # drop trailing junk that cannot end a value: commas, colons, a key without value
    for _ in range(3):
        r2 = re.sub(r',\s*$', "", r)
        r2 = re.sub(r'[,{]\s*"[^"]*"\s*:\s*$', lambda m: "{" if m.group(0).startswith("{") else "", r2)
        r2 = re.sub(r':\s*$', ': null', r2)
        r2 = re.sub(r'[,{]\s*"[^"]*"\s*$', lambda m: "{" if m.group(0).startswith("{") else "", r2)
        r2 = re.sub(r'(-?\d+\.)$', r'\g<1>0', r2)
        if r2 == r:
            break
        r = r2
    r += "".join(reversed(stack))
    r = re.sub(r",\s*([}\]])", r"\1", r)
    return r


_BARE_VALUE = re.compile(r'(?<=[:\[,])(\s*)([^\s"{}\[\],:][^"{}\[\],:]*?)(\s*)(?=[,}\]])')
_JSON_LITERAL = re.compile(r"-?\d+(\.\d+)?([eE][+-]?\d+)?|true|false|null")


def _quote_bare_values(s: str) -> str:
    """Quote bare tokens that are not valid JSON values, e.g. "igst":448S5.45 copied from OCR-corrupted text.
    The field then fails number parsing (counted wrong) instead of making the whole output unusable."""
    def fix(m):
        tok = m.group(2)
        return m.group(0) if _JSON_LITERAL.fullmatch(tok) else f'{m.group(1)}"{tok}"{m.group(3)}'
    return _BARE_VALUE.sub(fix, s)


def _loads(s: str):
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    # Python-style literals and trailing commas
    t = re.sub(r",\s*([}\]])", r"\1", s)
    t = re.sub(r"\bNone\b", "null", t)
    t = re.sub(r"\bTrue\b", "true", t)
    t = re.sub(r"\bFalse\b", "false", t)
    if "'" in t and '"' not in t:
        t = t.replace("'", '"')
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        return json.loads(_quote_bare_values(t))


def parse_output(raw: str) -> tuple[dict | None, dict]:
    """Parse a raw model output into a dict. Returns (obj or None, info)."""
    info = {"found": False, "complete": False, "repaired": False, "error": None}
    cand, complete = extract_json_text(raw or "")
    if cand is None:
        info["error"] = "no JSON object found"
        return None, info
    info["found"], info["complete"] = True, complete
    obj = None
    try:
        obj = _loads(cand)
    except (json.JSONDecodeError, ValueError):
        try:
            obj = _loads(repair_json(cand))
            info["repaired"] = True
        except (json.JSONDecodeError, ValueError) as e:
            info["error"] = f"invalid JSON: {e}"
            return None, info
    if isinstance(obj, list) and obj and isinstance(obj[0], dict):
        obj = obj[0]
    if not isinstance(obj, dict):
        info["error"] = "JSON is not an object"
        return None, info
    return obj, info


# --- value normalisation ----------------------------------------------------------------------------------
def to_number(x):
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x)
    if isinstance(x, str):
        s = x.strip()
        if s.lower() in _NULLS:
            return None
        neg = s.startswith(("-", "(-)")) or (s.startswith("(") and s.endswith(")"))
        s = re.sub(r"(?i)(rs\.?|inr|₹|rupees|%)", "", s)
        s = s.replace(",", "").replace(" ", "").replace("(-)", "").replace("(", "").replace(")", "")
        s = s.lstrip("+-").rstrip(".")
        if s.lower().endswith("only"):
            s = s[:-4]
        m = re.fullmatch(r"\d+(\.\d+)?", s)  # whole token must be a number: "448S5.45" is not 448
        if not m:
            return None
        v = float(m.group(0))
        return -v if neg else v
    return None


def parse_date(x) -> str | None:
    """Day-first date parsing; returns YYYY-MM-DD, the original string if unparseable, or None."""
    if x is None:
        return None
    s = str(x).strip()
    if s.lower() in _NULLS:
        return None
    s_clean = s.replace(",", " ").replace("  ", " ").strip()
    y = mo = d = None
    m = re.fullmatch(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", s_clean)
    if m:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    m = m or None
    if y is None:
        m = re.fullmatch(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{2,4})", s_clean)
        if m:
            d, mo, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
    if y is None:
        m = re.fullmatch(r"(\d{1,2})(?:st|nd|rd|th)?[-/. ]+([A-Za-z]+)[-/. ]+(\d{2,4})", s_clean)
        if m and m.group(2).lower() in _MONTHS:
            d, mo, y = int(m.group(1)), _MONTHS[m.group(2).lower()], int(m.group(3))
    if y is None:
        m = re.fullmatch(r"([A-Za-z]+)[-/. ]+(\d{1,2})(?:st|nd|rd|th)?[-/. ]+(\d{2,4})", s_clean)
        if m and m.group(1).lower() in _MONTHS:
            mo, d, y = _MONTHS[m.group(1).lower()], int(m.group(2)), int(m.group(3))
    if y is None:
        return s
    if y < 100:
        y += 2000
    try:
        return dt.date(y, mo, d).isoformat()
    except ValueError:
        return s


def _str(x):
    if x is None:
        return None
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        x = str(int(x)) if float(x).is_integer() else str(x)
    if not isinstance(x, str):
        x = json.dumps(x, ensure_ascii=False)
    s = " ".join(x.split())
    return None if s.lower() in _NULLS else s


_KEY_ALIASES = {
    "invoice_no": "invoice_number", "invoice_num": "invoice_number", "bill_no": "invoice_number",
    "date": "invoice_date", "seller": "seller_name", "buyer": "buyer_name", "supplier_name": "seller_name",
    "supplier_gstin": "seller_gstin", "customer_name": "buyer_name", "customer_gstin": "buyer_gstin",
    "pos": "place_of_supply", "items": "line_items", "total": "total_amount", "grand_total": "total_amount",
    "taxable_amount": "taxable_value", "sub_total": "taxable_value", "subtotal": "taxable_value",
}
_ITEM_ALIASES = {"hsn_code": "hsn", "hsn_sac": "hsn", "qty": "quantity", "price": "rate", "unit_price": "rate",
                 "gst": "gst_rate", "tax_rate": "gst_rate", "taxable_value": "amount", "name": "description",
                 "item": "description"}


def _keymap(d: dict, fields: list[str], aliases: dict) -> dict:
    out = {}
    for k, v in d.items():
        key = re.sub(r"[^a-z0-9]+", "_", str(k).strip().lower()).strip("_")
        key = aliases.get(key, key)
        if key in fields and key not in out:
            out[key] = v
    return out


def normalise(obj: dict | None) -> dict | None:
    """Coerce a parsed model output into the schema's types. Unknown keys are dropped."""
    if not isinstance(obj, dict):
        return None
    o = _keymap(obj, FIELDS, _KEY_ALIASES)
    out: dict = {}
    for f in FIELDS:
        v = o.get(f)
        if f == "line_items":
            items = []
            if isinstance(v, dict):
                v = [v]
            for it in v if isinstance(v, list) else []:
                if not isinstance(it, dict):
                    continue
                i = _keymap(it, ITEM_FIELDS, _ITEM_ALIASES)
                qty = to_number(i.get("quantity"))
                items.append({
                    "description": _str(i.get("description")),
                    "hsn": _str(i.get("hsn")),
                    "quantity": qty,
                    "rate": _round(to_number(i.get("rate"))),
                    "gst_rate": to_number(i.get("gst_rate")),
                    "amount": _round(to_number(i.get("amount"))),
                })
            out[f] = items
        elif f in MONEY_FIELDS:
            out[f] = _round(to_number(v))
        elif f == "invoice_date":
            out[f] = parse_date(v)
        elif f in ("seller_gstin", "buyer_gstin"):
            s = _str(v)
            out[f] = s.replace(" ", "").upper() if s else None
        else:
            out[f] = _str(v)
    return out


def _round(x):
    return None if x is None else round(x, 2)


def parse_and_normalise(raw: str) -> tuple[dict | None, dict]:
    obj, info = parse_output(raw)
    return normalise(obj), info
