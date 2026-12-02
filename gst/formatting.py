"""Formatting helpers: Indian money grouping, dates, quantities, amount in words, OCR noise."""
from __future__ import annotations

import datetime as dt
import random

MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
          "November", "December"]
MON = [m[:3] for m in MONTHS]


# --- money ----------------------------------------------------------------------------------------------
def group_indian(int_part: int) -> str:
    s = str(int_part)
    if len(s) <= 3:
        return s
    last3, rest = s[-3:], s[:-3]
    groups = []
    while len(rest) > 2:
        groups.insert(0, rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.insert(0, rest)
    return ",".join(groups) + "," + last3


def fmt_number(x: float, grouping: str = "indian", decimals: int = 2, drop_zero_paise: bool = False) -> str:
    """grouping: indian (1,23,456.00) / western (123,456.00) / none (123456.00)."""
    neg = x < 0
    x = abs(round(x + 0.0, decimals))
    int_part = int(x)
    frac = round(x - int_part, decimals)
    if grouping == "indian":
        s = group_indian(int_part)
    elif grouping == "western":
        s = f"{int_part:,}"
    else:
        s = str(int_part)
    if decimals > 0 and not (drop_zero_paise and frac < 0.005):
        s += "." + f"{frac:.{decimals}f}".split(".")[1]
    return ("-" if neg else "") + s


# --- dates ----------------------------------------------------------------------------------------------
DATE_FORMATS = [
    "dd/mm/yyyy", "dd-mm-yyyy", "dd.mm.yyyy", "dd-Mon-yyyy", "d Mon yyyy", "Month d, yyyy", "yyyy-mm-dd",
    "dd/mm/yy", "d-Mon-yy",
]


def fmt_date(d: dt.date, fmt: str) -> str:
    dd, mm, yyyy = f"{d.day:02d}", f"{d.month:02d}", str(d.year)
    if fmt == "dd/mm/yyyy":
        return f"{dd}/{mm}/{yyyy}"
    if fmt == "dd-mm-yyyy":
        return f"{dd}-{mm}-{yyyy}"
    if fmt == "dd.mm.yyyy":
        return f"{dd}.{mm}.{yyyy}"
    if fmt == "dd-Mon-yyyy":
        return f"{dd}-{MON[d.month - 1]}-{yyyy}"
    if fmt == "d Mon yyyy":
        return f"{d.day} {MON[d.month - 1]} {yyyy}"
    if fmt == "Month d, yyyy":
        return f"{MONTHS[d.month - 1]} {d.day}, {yyyy}"
    if fmt == "yyyy-mm-dd":
        return f"{yyyy}-{mm}-{dd}"
    if fmt == "dd/mm/yy":
        return f"{dd}/{mm}/{yyyy[2:]}"
    if fmt == "d-Mon-yy":
        return f"{d.day}-{MON[d.month - 1]}-{yyyy[2:]}"
    raise ValueError(fmt)


def financial_year(d: dt.date, style: str = "short") -> str:
    start = d.year if d.month >= 4 else d.year - 1
    if style == "long":
        return f"{start}-{str(start + 1)[2:]}"
    if style == "compact":
        return f"{str(start)[2:]}{str(start + 1)[2:]}"
    return f"{str(start)[2:]}-{str(start + 1)[2:]}"


# --- quantities and rates -------------------------------------------------------------------------------
def fmt_qty(q: float, style: str = "plain") -> str:
    """plain: 10 / 12.5 ; fixed2: 10.00 ; fixed3 (Tally): 10.000"""
    if style == "fixed2":
        return f"{q:.2f}"
    if style == "fixed3":
        return f"{q:.3f}"
    if abs(q - round(q)) < 1e-9:
        return str(int(round(q)))
    return f"{q:.2f}".rstrip("0").rstrip(".")


def fmt_pct(r: float, style: str = "plain") -> str:
    v = str(int(r)) if abs(r - round(r)) < 1e-9 else f"{r:g}"
    if style == "fixed2":
        v = f"{r:.2f}"
    if style == "space":
        return f"{v} %"
    if style == "bare":
        return v
    return f"{v}%"


# --- amount in words (Indian system) --------------------------------------------------------------------
_ONES = ["", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine", "Ten", "Eleven", "Twelve",
         "Thirteen", "Fourteen", "Fifteen", "Sixteen", "Seventeen", "Eighteen", "Nineteen"]
_TENS = ["", "", "Twenty", "Thirty", "Forty", "Fifty", "Sixty", "Seventy", "Eighty", "Ninety"]


def _two(n: int) -> str:
    if n < 20:
        return _ONES[n]
    return (_TENS[n // 10] + (" " + _ONES[n % 10] if n % 10 else "")).strip()


def _three(n: int) -> str:
    h, rest = divmod(n, 100)
    out = []
    if h:
        out.append(_ONES[h] + " Hundred")
    if rest:
        out.append(_two(rest))
    return " ".join(out)


def int_to_words_indian(n: int) -> str:
    if n == 0:
        return "Zero"
    parts = []
    crore, n = divmod(n, 10_000_000)
    lakh, n = divmod(n, 100_000)
    thousand, n = divmod(n, 1000)
    if crore:
        parts.append(int_to_words_indian(crore) + " Crore")
    if lakh:
        parts.append(_two(lakh) + " Lakh")
    if thousand:
        parts.append(_two(thousand) + " Thousand")
    if n:
        parts.append(_three(n))
    return " ".join(parts)


def amount_in_words(x: float, rng: random.Random) -> str:
    rupees = int(round(x, 2))
    paise = int(round((round(x, 2) - rupees) * 100))
    words = int_to_words_indian(rupees)
    style = rng.random()
    tail = f" and {_two(paise)} Paise" if paise else ""
    if style < 0.4:
        return f"INR {words}{tail} Only"
    if style < 0.75:
        return f"Rupees {words}{tail} Only"
    if style < 0.9:
        return f"{words} Rupees{tail} Only"
    return f"Rs. {words}{tail} Only".upper()


# --- OCR noise ------------------------------------------------------------------------------------------
_LABEL_SUBS = {
    "I": "l", "i": "l", "O": "0", "o": "0", "S": "5", "l": "1", "e": "c", "a": "o", "B": "8", "G": "6",
    "T": "7", "n": "r", "u": "v", "t": "f",
}


def noisy_label(label: str, rng: random.Random, level: float) -> str:
    """Corrupt a field label like an OCR engine would (lnvoice, GSTlN, T0tal). Values are never touched."""
    if level <= 0:
        return label
    out = []
    i = 0
    while i < len(label):
        ch = label[i]
        if label[i:i + 1] == "m" and rng.random() < level * 0.3:
            out.append("rn")
        elif ch in _LABEL_SUBS and rng.random() < level:
            out.append(_LABEL_SUBS[ch])
        elif ch == " " and rng.random() < level * 0.5:
            out.append(rng.choice(["", "  "]))
        else:
            out.append(ch)
        i += 1
    s = "".join(out)
    if s.endswith(":") and rng.random() < level:
        s = s[:-1] + rng.choice([";", ".", " :", ""])
    return s


_VALUE_SUBS = {"0": "O", "O": "0", "1": "l", "l": "1", "5": "S", "S": "5", "8": "B", "B": "8", "2": "Z",
               "6": "G", "I": "1"}


def corrupt_values(text: str, rng: random.Random, level: float = 0.02) -> str:
    """OCR stress test only: corrupt characters anywhere, values included (0<->O, 1<->l, 5<->S ...)."""
    out = []
    for ch in text:
        if ch in _VALUE_SUBS and rng.random() < level:
            out.append(_VALUE_SUBS[ch])
        elif ch == "." and rng.random() < level * 0.5:
            out.append(rng.choice([",", " ", ""]))
        else:
            out.append(ch)
    return "".join(out)


def whitespace_noise(text: str, rng: random.Random, level: float) -> str:
    """Random doubled spaces, trailing spaces and blank lines (light, keeps values intact)."""
    if level <= 0:
        return text
    lines = []
    for line in text.split("\n"):
        if line and rng.random() < level:
            idx = [i for i, c in enumerate(line) if c == " "]
            if idx:
                i = rng.choice(idx)
                line = line[:i] + " " * rng.randint(2, 4) + line[i + 1:]
        if rng.random() < level * 0.3:
            line = line + " " * rng.randint(1, 3)
        lines.append(line)
        if rng.random() < level * 0.2:
            lines.append("")
    return "\n".join(lines)
