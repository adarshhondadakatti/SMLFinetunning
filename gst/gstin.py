"""GSTIN checksum, validation and generation.

GSTIN layout (15 characters):
  2 digits  state code
  10 chars  PAN (5 letters, 4 digits, 1 letter; 4th letter = entity type)
  1 char    entity number for the same PAN in the state (1-9, A-Z)
  'Z'       default
  1 char    mod-36 checksum
"""
from __future__ import annotations

import random
import re
import string

from .states import STATES

CHARS = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
GSTIN_RE = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")

# PAN 4th character: entity type
ENTITY_TYPES = {
    "company": "C",
    "person": "P",
    "firm": "F",  # partnership firms and LLPs
    "huf": "H",
    "aop": "A",
    "trust": "T",
}


def checksum_char(first14: str) -> str:
    """Mod-36 checksum character for the first 14 characters of a GSTIN."""
    if len(first14) != 14:
        raise ValueError("need exactly 14 characters")
    total = 0
    for i, ch in enumerate(first14.upper()):
        code = CHARS.index(ch)
        factor = 1 if i % 2 == 0 else 2
        product = code * factor
        total += product // 36 + product % 36
    return CHARS[(36 - total % 36) % 36]


def is_valid_gstin(value) -> bool:
    """True if value is a well-formed GSTIN with a known state code and a correct checksum."""
    if not isinstance(value, str):
        return False
    g = value.strip().upper()
    if not GSTIN_RE.match(g):
        return False
    if g[:2] not in STATES:
        return False
    return checksum_char(g[:14]) == g[14]


def gstin_state_code(value) -> str | None:
    if not isinstance(value, str):
        return None
    g = value.strip().upper()
    if len(g) >= 2 and g[:2] in STATES:
        return g[:2]
    return None


def make_pan(rng: random.Random, entity: str = "company", initial: str | None = None) -> str:
    letters = string.ascii_uppercase
    first3 = "".join(rng.choice(letters) for _ in range(3))
    kind = ENTITY_TYPES.get(entity, "C")
    init = (initial or rng.choice(letters)).upper()
    if init not in letters:
        init = rng.choice(letters)
    digits = "".join(rng.choice(string.digits) for _ in range(4))
    if digits == "0000":
        digits = "0001"
    last = rng.choice(letters)
    return f"{first3}{kind}{init}{digits}{last}"


def make_gstin(rng: random.Random, state_code: str, entity: str = "company", initial: str | None = None) -> str:
    pan = make_pan(rng, entity, initial)
    entity_no = rng.choices("123456789ABC", weights=[60, 15, 8, 5, 3, 2, 2, 1, 1, 1, 1, 1])[0]
    first14 = f"{state_code}{pan}{entity_no}Z"
    return first14 + checksum_char(first14)
