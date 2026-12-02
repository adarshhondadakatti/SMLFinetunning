"""High-entropy pseudo names for TRAINING data only.

The v1 model "autocorrected" names it had never seen towards the small set of training names (Desai -> Desi,
Kapoor -> Kapra, Zeal -> Zalien, Insulation Tape -> Insulin Tape). Mixing plausible but unpredictable names into
training makes copying the only strategy that works. Generated strings never coincide with a test-pool string,
so the test sets stay disjoint from training.
"""
from __future__ import annotations

import random
import string

_ONSETS = ["k", "kh", "g", "gh", "ch", "j", "t", "th", "d", "dh", "n", "p", "ph", "b", "bh", "m", "y", "r", "l",
           "v", "sh", "s", "h", "tr", "pr", "sr", "kr", "gr", "dr", "br", "sw", "sn", "z", "f"]
_VOWELS = ["a", "a", "aa", "i", "ee", "u", "oo", "e", "ai", "o", "au", "ya", "ri"]
_CODAS = ["", "", "", "", "n", "m", "r", "sh", "t", "l", "k", "nd", "nt", "sh", "v", "y", "j"]
_BRAND_TAILS = ["tex", "ex", "ora", "ix", "on", "co", "tron", "vik", "ion", "ar", "el", "ia", "ux", "is", "o", "ka"]
_PRODUCT_NOUNS = {
    "electrical": ["Cable", "Switch", "Socket", "Fitting", "Lamp", "Starter", "Relay", "Isolator"],
    "hardware": ["Sealant", "Adhesive", "Anchor", "Clamp", "Primer", "Grout", "Mesh", "Bracket"],
    "fmcg": ["Masala", "Biscuit", "Pickle", "Cleaner", "Snack", "Syrup", "Flakes", "Powder"],
    "it": ["Adapter", "Dock", "Hub", "Scanner", "Headset", "Webcam", "Controller", "Module"],
    "pharma": ["Tablets", "Capsules", "Ointment", "Drops", "Gel", "Suspension", "Lotion", "Inhaler"],
    "textiles": ["Fabric", "Kurta", "Dupatta", "Shirting", "Lining", "Stole", "Towel", "Cushion Cover"],
    "auto": ["Bush", "Gasket", "Bearing", "Hose", "Belt", "Mount", "Sensor", "Pump"],
    "furniture": ["Cabinet", "Rack", "Stool", "Desk", "Locker", "Partition", "Shelf", "Bench"],
    "services": ["Services", "Support", "Consulting", "Charges", "Fees", "Maintenance", "Retainer", "Audit"],
}
_DISH_TAILS = ["Masala", "Curry", "Biryani", "Tikka", "Special Thali", "Pulao", "Kofta", "Paratha", "Dosa", "Halwa"]

_test_strings: set[str] | None = None


def _forbidden() -> set[str]:
    global _test_strings
    if _test_strings is None:
        from .pools import all_pool_strings
        _test_strings = {s.lower() for s in all_pool_strings("test")}
    return _test_strings


def word(rng: random.Random, syllables: tuple[int, int] = (2, 3)) -> str:
    """A pronounceable Indian-sounding pseudo word, e.g. 'Bharuvan', 'Kreeshat'."""
    for _ in range(20):
        n = rng.randint(*syllables)
        w = "".join(rng.choice(_ONSETS) + rng.choice(_VOWELS) for _ in range(n)) + rng.choice(_CODAS)
        w = w.capitalize()
        if 4 <= len(w) <= 12 and w.lower() not in _forbidden():
            return w
    return "Kavran"


def brand(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.5:
        return word(rng, (1, 2)) + rng.choice(_BRAND_TAILS)
    if r < 0.8:
        return word(rng, (2, 3))
    return word(rng, (1, 2)).upper()[:6]


def model_code(rng: random.Random) -> str:
    L = string.ascii_uppercase
    forms = [
        f"{rng.choice(L)}{rng.choice(L)}-{rng.randint(10, 999)}",
        f"Model {rng.choice(L)}{rng.randint(1, 99)}",
        f"Type {rng.choice(L)}{rng.randint(1, 9)}",
        f"Code {rng.randint(1000, 99999)}",
        f"{rng.randint(2, 9)}{rng.choice(L)}{rng.randint(10, 99)}",
        f"Sr. {rng.randint(1, 12)}",
        f"Art. {rng.randint(100, 9999)}",
    ]
    return rng.choice(forms)


def product_name(rng: random.Random, btype: str) -> str:
    nouns = _PRODUCT_NOUNS.get(btype, _PRODUCT_NOUNS["hardware"])
    return f"{word(rng, (1, 3))} {rng.choice(nouns)}"


def dish(rng: random.Random) -> str:
    return f"{word(rng, (2, 3))} {rng.choice(_DISH_TAILS)}"
