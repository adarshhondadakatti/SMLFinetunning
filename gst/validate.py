"""Business-rule checks (plan section 7), used by evaluate.py and the demo.

An invoice that passes every check is auto-approved; one that fails any check is flagged for human review.
A check that cannot run (missing inputs it does not own) is skipped, not failed.
"""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import asdict, dataclass

from .gstin import gstin_state_code, is_valid_gstin
from .states import STATES, canonical_state

TOL = 1.0  # rupees: round-off and per-group tax rounding stay well inside this

CHECK_LABELS = {
    "required_fields": "Required fields present",
    "gstin_valid": "GSTIN checksum",
    "tax_type": "Tax type matches place of supply",
    "line_items_sum": "Line items add up",
    "tax_sum": "Tax adds up",
    "total_sum": "Total adds up",
    "values_in_text": "Values found in the invoice",
}


def _alnum(s: str) -> str:
    return re.sub(r"[^0-9a-z]", "", str(s).casefold())


_GROUPED = re.compile(r"(?<![\d,])(?:\d{1,3}(?:,\d{2})*,\d{3}|\d{1,3}(?:,\d{3})+)(?![\d,])")


def _degroup(text: str) -> str:
    """1,23,456.00 / 123,456.00 -> 123456.00, leaving CSV delimiters between numbers alone."""
    return _GROUPED.sub(lambda m: m.group(0).replace(",", ""), text)


def _money_in_text(x: float, text_nocomma: str) -> bool:
    s = f"{x:.2f}"
    pats = [re.escape(s)]
    if s.endswith(".00"):
        pats.append(re.escape(s[:-3]) + r"(?![.\d])")
    elif s.endswith("0"):
        pats.append(re.escape(s[:-1]) + r"(?!\d)")
    # not preceded by a digit or by "digit." (so "Rs.66219.00" matches but "1.66219" does not)
    return any(re.search(r"(?<!\d)(?<!\d\.)" + p, text_nocomma) for p in pats)


def grounding_check(inv: dict, text: str) -> Check:
    """Every identifying value must literally occur in the source text (ignoring case, spaces and punctuation
    for names). Catches values copied from elsewhere (e.g. a prompt example) or invented, which the arithmetic
    checks cannot catch when the invented invoice is internally consistent."""
    flat_ws = re.sub(r"\s+", "", text).upper()
    flat_an = _alnum(text)
    nocomma = _degroup(text)
    missing = []
    for f in ("invoice_number", "seller_gstin", "buyer_gstin"):
        v = inv.get(f)
        if isinstance(v, str) and v.strip() and re.sub(r"\s+", "", v).upper() not in flat_ws:
            missing.append(f)
    for f in ("seller_name", "buyer_name"):
        v = inv.get(f)
        if isinstance(v, str) and _alnum(v) and _alnum(v) not in flat_an:
            missing.append(f)
    items = inv.get("line_items") if isinstance(inv.get("line_items"), list) else []
    bad_items = [i + 1 for i, it in enumerate(items) if isinstance(it, dict)
                 and isinstance(it.get("description"), str) and _alnum(it["description"])
                 and _alnum(it["description"]) not in flat_an]
    if bad_items:
        missing.append("description of line " + ", ".join(map(str, bad_items[:5])) + ("…" if len(bad_items) > 5 else ""))
    total = _num(inv.get("total_amount"))
    if total is not None and not _money_in_text(total, nocomma):
        missing.append("total_amount")
    return Check("values_in_text", "fail" if missing else "pass",
                 ("not found in the invoice: " + "; ".join(missing)) if missing else "")


@dataclass
class Check:
    name: str
    status: str  # pass / fail / skip
    detail: str = ""

    @property
    def label(self) -> str:
        return CHECK_LABELS.get(self.name, self.name)


def _num(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, float)):
        return float(x)
    return None


def _valid_iso_date(x) -> bool:
    if not isinstance(x, str):
        return False
    try:
        dt.date.fromisoformat(x)
        return True
    except ValueError:
        return False


def check_invoice(inv: dict | None, text: str | None = None) -> list[Check]:
    """Run all checks on a (normalised) invoice dict. Pass the invoice text to also run the
    values-in-text check (skipped without it)."""
    if not isinstance(inv, dict):
        return [Check(n, "fail", "no usable JSON") for n in CHECK_LABELS]
    checks = _arith_checks(inv)
    checks.append(grounding_check(inv, text) if text else Check("values_in_text", "skip", "no source text"))
    return checks


def _arith_checks(inv: dict) -> list[Check]:
    checks: list[Check] = []
    items = inv.get("line_items") if isinstance(inv.get("line_items"), list) else []
    items = [it for it in items if isinstance(it, dict)]

    # 1. required fields
    missing = []
    if not isinstance(inv.get("invoice_number"), str) or not inv.get("invoice_number", "").strip():
        missing.append("invoice_number")
    if not _valid_iso_date(inv.get("invoice_date")):
        missing.append("invoice_date")
    if not isinstance(inv.get("seller_gstin"), str) or not inv.get("seller_gstin"):
        missing.append("seller_gstin")
    if _num(inv.get("total_amount")) is None:
        missing.append("total_amount")
    if not items:
        missing.append("line_items")
    checks.append(Check("required_fields", "fail" if missing else "pass",
                        ("missing: " + ", ".join(missing)) if missing else ""))

    # 2. GSTIN checksum
    seller_g, buyer_g = inv.get("seller_gstin"), inv.get("buyer_gstin")
    bad = []
    if seller_g is not None and not is_valid_gstin(seller_g):
        bad.append(f"seller {seller_g}")
    if buyer_g is not None and not is_valid_gstin(buyer_g):
        bad.append(f"buyer {buyer_g}")
    if seller_g is None and buyer_g is None:
        checks.append(Check("gstin_valid", "skip", "no GSTIN"))
    else:
        checks.append(Check("gstin_valid", "fail" if bad else "pass", ("invalid: " + ", ".join(bad)) if bad else ""))

    cgst, sgst, igst = (_num(inv.get(k)) for k in ("cgst", "sgst", "igst"))
    taxable, total = _num(inv.get("taxable_value")), _num(inv.get("total_amount"))

    # 3. tax type
    seller_code = gstin_state_code(seller_g)
    pos_state = canonical_state(inv.get("place_of_supply"))
    source = "place of supply"
    if pos_state is None:
        bcode = gstin_state_code(buyer_g)
        pos_state = STATES.get(bcode) if bcode else None
        source = "buyer GSTIN"
    if seller_code is None or pos_state is None or None in (cgst, sgst, igst):
        checks.append(Check("tax_type", "skip", "seller state or place of supply unknown"))
    else:
        intra = STATES[seller_code] == pos_state
        if cgst == 0 and sgst == 0 and igst == 0:
            ok, why = True, "no tax"
        elif intra:
            ok = abs(igst) < 0.005 and abs(cgst - sgst) <= 0.05
            why = f"intra-state ({pos_state} via {source}): expected CGST = SGST and no IGST"
        else:
            ok = abs(cgst) < 0.005 and abs(sgst) < 0.005
            why = f"inter-state ({STATES[seller_code]} → {pos_state}): expected IGST only"
        checks.append(Check("tax_type", "pass" if ok else "fail", "" if ok else why))

    # 4. line items add up
    amounts = [_num(it.get("amount")) for it in items]
    if not items or taxable is None:
        checks.append(Check("line_items_sum", "skip" if not items else "fail", "no taxable value" if items else "no items"))
    elif None in amounts:
        checks.append(Check("line_items_sum", "fail", "a line has no amount"))
    else:
        s = sum(amounts)
        ok = abs(s - taxable) <= TOL
        checks.append(Check("line_items_sum", "pass" if ok else "fail",
                            "" if ok else f"lines sum to {s:.2f}, taxable value {taxable:.2f}"))

    # 5. tax adds up
    rates = [_num(it.get("gst_rate")) for it in items]
    if not items or None in (cgst, sgst, igst):
        checks.append(Check("tax_sum", "skip" if not items else "fail", "tax amounts missing" if items else "no items"))
    elif None in amounts or None in rates:
        checks.append(Check("tax_sum", "fail", "a line has no amount or GST rate"))
    else:
        expected = sum(a * r / 100 for a, r in zip(amounts, rates))
        got = cgst + sgst + igst
        ok = abs(expected - got) <= TOL
        checks.append(Check("tax_sum", "pass" if ok else "fail",
                            "" if ok else f"lines imply tax {expected:.2f}, invoice shows {got:.2f}"))

    # 6. total adds up
    if None in (taxable, total, cgst, sgst, igst):
        checks.append(Check("total_sum", "fail", "amounts missing"))
    else:
        expected = taxable + cgst + sgst + igst
        ok = abs(expected - total) <= TOL
        checks.append(Check("total_sum", "pass" if ok else "fail",
                            "" if ok else f"taxable + tax = {expected:.2f}, total {total:.2f}"))
    return checks


def auto_approved(checks: list[Check]) -> bool:
    return all(c.status != "fail" for c in checks)


def checks_to_dicts(checks: list[Check]) -> list[dict]:
    return [asdict(c) for c in checks]
