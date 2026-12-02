"""Indian GST state codes, canonical state names and aliases."""
from __future__ import annotations

import re

STATES: dict[str, str] = {
    "01": "Jammu and Kashmir",
    "02": "Himachal Pradesh",
    "03": "Punjab",
    "04": "Chandigarh",
    "05": "Uttarakhand",
    "06": "Haryana",
    "07": "Delhi",
    "08": "Rajasthan",
    "09": "Uttar Pradesh",
    "10": "Bihar",
    "11": "Sikkim",
    "12": "Arunachal Pradesh",
    "13": "Nagaland",
    "14": "Manipur",
    "15": "Mizoram",
    "16": "Tripura",
    "17": "Meghalaya",
    "18": "Assam",
    "19": "West Bengal",
    "20": "Jharkhand",
    "21": "Odisha",
    "22": "Chhattisgarh",
    "23": "Madhya Pradesh",
    "24": "Gujarat",
    "26": "Dadra and Nagar Haveli and Daman and Diu",
    "27": "Maharashtra",
    "29": "Karnataka",
    "30": "Goa",
    "31": "Lakshadweep",
    "32": "Kerala",
    "33": "Tamil Nadu",
    "34": "Puducherry",
    "35": "Andaman and Nicobar Islands",
    "36": "Telangana",
    "37": "Andhra Pradesh",
    "38": "Ladakh",
    "97": "Other Territory",
}

NAME_TO_CODE: dict[str, str] = {name: code for code, name in STATES.items()}

# Short forms seen on invoices (vehicle-registration style) and old / alternative names.
ABBREVIATIONS: dict[str, str] = {
    "JK": "Jammu and Kashmir", "HP": "Himachal Pradesh", "PB": "Punjab", "CH": "Chandigarh",
    "UK": "Uttarakhand", "UA": "Uttarakhand", "HR": "Haryana", "DL": "Delhi", "RJ": "Rajasthan",
    "UP": "Uttar Pradesh", "BR": "Bihar", "SK": "Sikkim", "AR": "Arunachal Pradesh", "NL": "Nagaland",
    "MN": "Manipur", "MZ": "Mizoram", "TR": "Tripura", "ML": "Meghalaya", "AS": "Assam",
    "WB": "West Bengal", "JH": "Jharkhand", "OD": "Odisha", "OR": "Odisha", "CG": "Chhattisgarh",
    "CT": "Chhattisgarh", "MP": "Madhya Pradesh", "GJ": "Gujarat", "MH": "Maharashtra",
    "KA": "Karnataka", "GA": "Goa", "LD": "Lakshadweep", "KL": "Kerala", "TN": "Tamil Nadu",
    "PY": "Puducherry", "AN": "Andaman and Nicobar Islands", "TS": "Telangana", "TG": "Telangana",
    "AP": "Andhra Pradesh", "LA": "Ladakh",
}

ALIASES: dict[str, str] = {
    "orissa": "Odisha",
    "pondicherry": "Puducherry",
    "new delhi": "Delhi",
    "nct of delhi": "Delhi",
    "delhi ncr": "Delhi",
    "uttaranchal": "Uttarakhand",
    "jammu & kashmir": "Jammu and Kashmir",
    "j&k": "Jammu and Kashmir",
    "andaman & nicobar islands": "Andaman and Nicobar Islands",
    "andaman and nicobar": "Andaman and Nicobar Islands",
    "dadra & nagar haveli and daman & diu": "Dadra and Nagar Haveli and Daman and Diu",
    "daman and diu": "Dadra and Nagar Haveli and Daman and Diu",
    "dadra and nagar haveli": "Dadra and Nagar Haveli and Daman and Diu",
    "chattisgarh": "Chhattisgarh",
    "telengana": "Telangana",
    "tamilnadu": "Tamil Nadu",
}

# Short forms used on invoices for a few states (printed instead of the full name sometimes).
DISPLAY_SHORT: dict[str, str] = {
    "Jammu and Kashmir": "J&K",
    "Andaman and Nicobar Islands": "Andaman & Nicobar Islands",
    "Dadra and Nagar Haveli and Daman and Diu": "Dadra & Nagar Haveli and Daman & Diu",
}

# First two digits of PIN codes per state (used only to make addresses look plausible).
PIN_PREFIXES: dict[str, list[int]] = {
    "Maharashtra": [40, 41, 42, 43, 44], "Gujarat": [36, 37, 38, 39], "Karnataka": [56, 57, 58, 59],
    "Tamil Nadu": [60, 61, 62, 63, 64], "Delhi": [11], "Uttar Pradesh": [20, 21, 22, 23, 24, 25, 26, 27, 28],
    "West Bengal": [70, 71, 72, 73, 74], "Telangana": [50], "Rajasthan": [30, 31, 32, 33, 34],
    "Madhya Pradesh": [45, 46, 47, 48], "Kerala": [67, 68, 69], "Punjab": [14, 15, 16], "Haryana": [12, 13],
    "Bihar": [80, 81, 82, 83, 84, 85], "Odisha": [75, 76, 77], "Andhra Pradesh": [51, 52, 53],
    "Assam": [78], "Jharkhand": [81, 82, 83], "Chhattisgarh": [49], "Uttarakhand": [24, 26],
    "Goa": [40], "Himachal Pradesh": [17],
}


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower().replace(".", ""))


def canonical_state(value) -> str | None:
    """Map a printed place-of-supply string to the canonical state name.

    Handles "Maharashtra", "MAHARASHTRA", "27-Maharashtra", "Maharashtra (27)", "27", "MH",
    "State Code: 27" and common aliases. Returns None if nothing matches.
    """
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    low = _clean(text)
    # Exact name or alias
    for name in STATES.values():
        if low == name.lower():
            return name
    if low in ALIASES:
        return ALIASES[low]
    # Strip codes and punctuation: "27-maharashtra", "maharashtra (27)", "(27) maharashtra"
    stripped = re.sub(r"[\(\)\[\]:,\-]", " ", low)
    stripped = re.sub(r"\b(state|code|name|place of supply|pos)\b", " ", stripped)
    stripped = re.sub(r"\b\d{1,2}\b", " ", stripped)
    stripped = re.sub(r"\s+", " ", stripped).strip()
    if stripped:
        for name in STATES.values():
            if stripped == name.lower():
                return name
        if stripped in ALIASES:
            return ALIASES[stripped]
        if stripped.upper() in ABBREVIATIONS:
            return ABBREVIATIONS[stripped.upper()]
        for short_name, full in DISPLAY_SHORT.items():
            if stripped == full.lower():
                return short_name
        # "&" vs "and"
        amp = stripped.replace("&", "and")
        amp = re.sub(r"\s+", " ", amp)
        for name in STATES.values():
            if amp == name.lower():
                return name
    # Bare code
    m = re.fullmatch(r"\D*(\d{1,2})\D*", text)
    if m:
        code = m.group(1).zfill(2)
        if code in STATES:
            return STATES[code]
    return None


def state_code(name: str) -> str:
    return NAME_TO_CODE[name]
