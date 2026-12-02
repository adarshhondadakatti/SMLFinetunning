"""Synthetic GST invoice generator (plan section 5).

Pipeline for one example:
  1. pick a layout family (the layout's profile constrains the invoice: B2C share, item counts, business types)
  2. sample a ground-truth invoice: parties, items, taxes, round-off, traps, deliberately absent fields
  3. render it to text with the layout family (gst.layouts)
  4. build the target JSON from the ground truth (gst.schema)

The target only contains values that are printed in the text; anything not printed is null.
"""
from __future__ import annotations

import datetime as dt
import math
import random
import string
from collections import defaultdict

from . import catalog
from .formatting import corrupt_values, financial_year
from .gstin import make_gstin
from .pools import EntityPools, Party
from .schema import canonical
from .states import NAME_TO_CODE, STATES

ALL_TYPES = catalog.GOODS_TYPES + ["services"]

# Business types a seller with many line items plausibly mixes (a hardware store also sells electricals ...)
RELATED: dict[str, list[str]] = {
    "hardware": ["electrical"], "electrical": ["hardware"], "fmcg": ["pharma"], "pharma": ["fmcg"],
    "it": ["furniture"], "furniture": ["it"], "auto": ["hardware"], "textiles": [],
}

# style, allowed business types, B2C share, item-count profile, long invoices allowed,
# P(HSN printed), P(place of supply printed), P(line discounts), P(ship-to block), P(upper-case names)
PROFILES: dict[str, dict] = {
    "tally_classic": dict(style="standard", btypes=ALL_TYPES, b2c=0.12, items="table", long=True, hsn=0.97,
                          pos=0.92, disc=0.3, ship=0.35, upper=0.35, round=0.8),
    "modern_table": dict(style="standard", btypes=ALL_TYPES, b2c=0.15, items="table", long=True, hsn=0.9,
                         pos=0.9, disc=0.25, ship=0.3, upper=0.1, round=0.7),
    "service_invoice": dict(style="standard", btypes=["services"], b2c=0.05, items="service", long=False,
                            hsn=0.9, pos=0.92, disc=0.05, ship=0.0, upper=0.15, round=0.6),
    "distributor": dict(style="standard", btypes=["fmcg", "pharma"], b2c=0.0, items="table", long=True,
                        hsn=0.95, pos=0.85, disc=0.6, ship=0.1, upper=0.5, round=0.9),
    "two_column": dict(style="standard", btypes=ALL_TYPES, b2c=0.1, items="table", long=True, hsn=0.9, pos=0.9,
                       disc=0.2, ship=0.35, upper=0.2, round=0.75),
    "einvoice_kv": dict(style="key_value", btypes=ALL_TYPES, b2c=0.0, items="table", long=True, hsn=1.0,
                        pos=1.0, disc=0.2, ship=0.25, upper=0.4, round=0.6),
    "list_format": dict(style="key_value", btypes=ALL_TYPES, b2c=0.2, items="small", long=False, hsn=0.8,
                        pos=0.85, disc=0.15, ship=0.1, upper=0.1, round=0.7),
    "csv_export": dict(style="key_value", btypes=ALL_TYPES, b2c=0.15, items="table", long=True, hsn=0.9,
                       pos=0.9, disc=0.15, ship=0.0, upper=0.2, round=0.6),
    "email_message": dict(style="message", btypes=ALL_TYPES, b2c=0.1, items="message", long=False, hsn=0.6,
                          pos=0.7, disc=0.1, ship=0.1, upper=0.0, round=0.8),
    "whatsapp_message": dict(style="message", btypes=["hardware", "electrical", "fmcg", "textiles", "auto"],
                             b2c=0.3, items="message", long=False, hsn=0.4, pos=0.5, disc=0.1, ship=0.0,
                             upper=0.1, round=0.85),
    "thermal_receipt": dict(style="receipt", btypes=catalog.RETAIL_TYPES, b2c=0.92, items="receipt",
                            long=False, hsn=0.55, pos=0.45, disc=0.15, ship=0.0, upper=0.8, round=0.85),
    "restaurant_bill": dict(style="receipt", btypes=["restaurant"], b2c=1.0, items="restaurant", long=False,
                            hsn=0.0, pos=0.35, disc=0.0, ship=0.0, upper=0.6, round=0.85),
    "ocr_scrambled": dict(style="ocr", btypes=ALL_TYPES, b2c=0.15, items="table", long=True, hsn=0.9, pos=0.85,
                          disc=0.2, ship=0.25, upper=0.3, round=0.75),
}

LAYOUTS = list(PROFILES)
HELD_OUT_LAYOUTS = ["two_column", "csv_export"]
TRAIN_LAYOUTS = [l for l in LAYOUTS if l not in HELD_OUT_LAYOUTS]
STYLES = sorted({p["style"] for p in PROFILES.values()})

# Training mix: standard layouts a bit more often than the others.
LAYOUT_WEIGHTS = {
    "tally_classic": 12, "modern_table": 12, "service_invoice": 7, "distributor": 8, "two_column": 8,
    "einvoice_kv": 9, "list_format": 7, "csv_export": 6, "email_message": 7, "whatsapp_message": 7,
    "thermal_receipt": 9, "restaurant_bill": 6, "ocr_scrambled": 9,
}

DATE_START = dt.date(2023, 4, 1)
DATE_END = dt.date(2026, 11, 15)
ABSENT_RATE = 0.15


def _rand_date(rng: random.Random) -> dt.date:
    span = (DATE_END - DATE_START).days
    # a bit more weight on recent invoices
    u = rng.random() ** 0.8
    return DATE_START + dt.timedelta(days=int(u * span))


def _n_items(rng: random.Random, kind: str, long_ok: bool) -> int:
    if kind == "table":
        if long_ok and rng.random() < 0.04:
            return rng.choices([rng.randint(20, 28), rng.randint(29, 40)], weights=[65, 35])[0]
        return rng.choices([1, 2, 3, 4, 5, 6, rng.randint(7, 10), rng.randint(11, 15)],
                           weights=[13, 16, 15, 12, 9, 7, 18, 10])[0]
    if kind == "service":
        return rng.choices([1, 2, 3, 4], weights=[40, 30, 20, 10])[0]
    if kind == "small":
        return rng.choices([1, 2, 3, 4, 5, rng.randint(6, 8)], weights=[15, 22, 22, 16, 12, 13])[0]
    if kind == "message":
        return rng.choices([1, 2, 3, 4, 5], weights=[22, 30, 25, 15, 8])[0]
    if kind == "receipt":
        return rng.choices([1, 2, 3, rng.randint(4, 7), rng.randint(8, 14)], weights=[10, 15, 18, 37, 20])[0]
    if kind == "restaurant":
        return rng.randint(2, 10)
    raise ValueError(kind)


def _invoice_number(rng: random.Random, d: dt.date, state: str) -> str:
    n = rng.choice([rng.randint(1, 999), rng.randint(100, 9999), rng.randint(1000, 99999)])
    fy, fyl, fyc = financial_year(d), financial_year(d, "long"), financial_year(d, "compact")
    prefix = rng.choice(["INV", "GST", "TI", "SI", "B", "RI", "TX", "S"])
    abbr = {v: k for k, v in _STATE_ABBR.items()}.get(state, "IN")
    forms = [
        f"{prefix}/{fy}/{n:04d}", f"{prefix}/{fyl}/{n}", f"{prefix}-{n}", f"{n:05d}", f"{abbr}/{n:03d}/{fy}",
        f"{d.year}{d.month:02d}{n % 10000:04d}", f"{prefix}{fyc}-{n:05d}", f"{rng.choice(string.ascii_uppercase)}{n}",
        f"{fyc}/{rng.choice('ABCDE')}/{n:04d}", f"{prefix}-{d.year}-{n:06d}", str(n),
    ]
    return rng.choice(forms)[:16]


_STATE_ABBR = {
    "MH": "Maharashtra", "GJ": "Gujarat", "KA": "Karnataka", "TN": "Tamil Nadu", "DL": "Delhi",
    "UP": "Uttar Pradesh", "WB": "West Bengal", "TS": "Telangana", "RJ": "Rajasthan", "MP": "Madhya Pradesh",
    "KL": "Kerala", "PB": "Punjab", "HR": "Haryana", "BR": "Bihar", "OD": "Odisha", "AP": "Andhra Pradesh",
    "AS": "Assam", "JH": "Jharkhand", "CG": "Chhattisgarh", "UK": "Uttarakhand", "GA": "Goa",
    "HP": "Himachal Pradesh",
}


def _upper_maybe(name: str, rng: random.Random, p: float) -> str:
    return name.upper() if rng.random() < p else name


PSEUDO_PRODUCT_RATE = 0.2  # train only: share of lines whose product name is a generated, unpredictable one
MODEL_CODE_RATE = 0.3      # train only: share of lines with a random model code appended


def _describe(item: catalog.Item, rng: random.Random, pools: EntityPools, btype: str) -> str:
    name, code = item.name, ""
    if pools.split == "train":  # extra random draws only for training data; test generation is unchanged
        from . import pseudo
        if rng.random() < PSEUDO_PRODUCT_RATE:
            name = pseudo.product_name(rng, btype)
        if rng.random() < MODEL_CODE_RATE:
            code = " " + pseudo.model_code(rng)
    spec = rng.choice(item.specs) if item.specs and rng.random() < 0.85 else ""
    if btype == "services":
        extra = ""
        r = rng.random()
        if r < 0.25:
            extra = rng.choice([" - Phase 1", " - Phase 2", " (Project Alpha)", " - Q2", " - Site Visit"])
        elif r < 0.45:
            extra = rng.choice([" for the month", " - Monthly", " - Annual"])
        return f"{name}{(' - ' + spec) if spec else ''}{extra}"
    brand = pools.brand(rng) if rng.random() < 0.55 else ""
    if spec:
        forms = [f"{brand} {name} {spec}", f"{name} {spec}", f"{name} - {spec}",
                 f"{name} ({spec})", f"{brand} {name} ({spec})"]
    else:
        forms = [f"{brand} {name}", name]
    return " ".join((rng.choice(forms) + code).split())


def _shorten(desc: str, rng: random.Random, width: int) -> str:
    s = desc.upper()
    if len(s) <= width:
        return s
    if rng.random() < 0.5:
        cut = s[:width].rsplit(" ", 1)[0]
        cut = cut if len(cut) >= width // 2 else s[:width]
    else:
        cut = s[:width]
    return cut.rstrip(" (-,/")  # never end on a dangling "(" or "-"


def _trap_id(rng: random.Random, kind: str, d: dt.date) -> str:
    if kind == "po":
        return rng.choice([f"PO/{d.year}/{rng.randint(100, 9999)}", f"45{rng.randint(10000000, 99999999)}",
                           f"PO-{rng.randint(1000, 99999)}", f"{rng.choice(string.ascii_uppercase)}{rng.randint(100, 999)}/{financial_year(d)}"])
    if kind == "challan":
        return rng.choice([f"DC-{rng.randint(100, 9999)}", f"DC/{rng.randint(10, 999)}/{financial_year(d)}",
                           f"{rng.randint(1000, 9999)}"])
    if kind == "eway":
        return f"{rng.randint(1, 9)}{rng.randint(0, 10**11 - 1):011d}"
    if kind == "vehicle":
        st = rng.choice(list(_STATE_ABBR))
        return f"{st} {rng.randint(1, 50):02d} {rng.choice(string.ascii_uppercase)}{rng.choice(string.ascii_uppercase)} {rng.randint(1000, 9999)}"
    if kind == "lr":
        return f"{rng.choice(['LR', 'GR', 'CN'])}-{rng.randint(1000, 99999)}"
    if kind == "irn":
        return "".join(rng.choice("0123456789abcdef") for _ in range(64))
    if kind == "ack":
        return f"1{d.year % 100}{rng.randint(10**11, 10**12 - 1)}"
    if kind == "acno":
        return str(rng.randint(10**10, 10**15 - 1))
    if kind == "ifsc":
        return "".join(rng.choice(string.ascii_uppercase) for _ in range(4)) + "0" + f"{rng.randint(0, 999999):06d}"
    if kind == "fssai":
        return f"1{rng.randint(10**12, 10**13 - 1)}"
    if kind == "dl":
        return f"{rng.choice(list(_STATE_ABBR))}-{rng.choice(['20B', '21B', '20', '21'])}-{rng.randint(10000, 999999)}"
    if kind == "cin":
        return (f"U{rng.randint(10000, 99999)}{rng.choice(list(_STATE_ABBR))}{rng.randint(1995, 2022)}"
                f"PTC{rng.randint(100000, 999999)}")
    if kind == "kot":
        return str(rng.randint(10, 9999))
    raise ValueError(kind)


def sample_invoice(rng: random.Random, pools: EntityPools, layout: str) -> dict:
    prof = PROFILES[layout]
    d = _rand_date(rng)
    btype = rng.choice(prof["btypes"])
    b2c = rng.random() < prof["b2c"]

    # --- seller -----------------------------------------------------------------------------------
    seller_btype = btype
    if layout == "thermal_receipt":
        seller_btype = "retail"
    seller = pools.business(rng, seller_btype)
    seller_initial = seller.name.replace("Shree ", "").replace("Shri ", "").replace("Sri ", "")[0]
    seller_gstin = make_gstin(rng, NAME_TO_CODE[seller.state], seller.entity, seller_initial)
    seller_name = _upper_maybe(seller.name, rng, prof["upper"])

    # --- buyer ------------------------------------------------------------------------------------
    buyer: Party | None = None
    buyer_gstin = None
    buyer_name = None
    online = False
    if not b2c:
        same_state = rng.random() < 0.6
        bstate = seller.state if same_state else pools.state(rng, exclude=seller.state)
        buyer = pools.business(rng, rng.choice(ALL_TYPES + ["retail"]), bstate)
        buyer_gstin = make_gstin(rng, NAME_TO_CODE[bstate], buyer.entity, buyer.name[0])
        buyer_name = _upper_maybe(buyer.name, rng, prof["upper"] * 0.8)
        pos = bstate
    else:
        if layout in ("thermal_receipt", "restaurant_bill"):
            pos = seller.state
            if rng.random() < 0.55:
                buyer = pools.consumer(rng, seller.state)
                buyer_name = buyer.name
        else:
            online = rng.random() < 0.15
            cstate = pools.state(rng, exclude=seller.state) if online else seller.state
            if rng.random() < 0.25:  # unregistered business buyer: name but no GSTIN
                buyer = pools.business(rng, rng.choice(ALL_TYPES), cstate)
            else:
                buyer = pools.consumer(rng, cstate)
            buyer_name = _upper_maybe(buyer.name, rng, prof["upper"] * 0.5)
            pos = cstate
    intra = pos == seller.state

    ship_to = None
    ship_gstin = None
    if buyer is not None and not b2c and rng.random() < prof["ship"]:
        if rng.random() < 0.4:
            ship_to = pools.business(rng, rng.choice(ALL_TYPES), buyer.state)
            ship_to.name = buyer.name
        else:
            ship_to = pools.business(rng, rng.choice(ALL_TYPES + ["retail"]),
                                     buyer.state if rng.random() < 0.7 else pools.state(rng))
        if rng.random() < 0.6:
            ship_gstin = make_gstin(rng, NAME_TO_CODE[ship_to.state], ship_to.entity, ship_to.name[0])

    # --- items ------------------------------------------------------------------------------------
    n = _n_items(rng, prof["items"], prof["long"])
    items = []
    disc_on = rng.random() < prof["disc"]
    if btype == "restaurant":
        menu = catalog.menu_for(pools.split)
        for name, lo, hi in rng.sample(menu, min(n, len(menu))):
            if pools.split == "train" and rng.random() < 0.3:  # unpredictable dish names (train only)
                from . import pseudo
                name = pseudo.dish(rng)
            qty = rng.choices([1, 2, 3, 4], weights=[60, 28, 8, 4])[0]
            rate = float(round(rng.uniform(lo, hi) / 5) * 5)
            items.append(dict(description=_upper_maybe(name, rng, prof["upper"]), hsn=None, qty=qty, unit="",
                              rate=rate, gst_rate=5, disc_pct=0.0, disc_amt=0.0))
    else:
        types = [btype]
        if n >= 10 and btype in RELATED and prof["items"] == "table" and rng.random() < 0.7:
            types += [t for t in RELATED[btype] if t in prof["btypes"] or layout not in ("distributor",)]
        pool = [(t, it) for t in types for it in catalog.items_for(t, pools.split) if it.available_on(d)]
        rng.shuffle(pool)
        seen_desc = set()
        for i in range(n):
            t, it = pool[i] if i < len(pool) else rng.choice(pool)
            desc = _describe(it, rng, pools, t)
            tries = 0
            while desc in seen_desc and tries < 5:
                desc = _describe(it, rng, pools, t)
                tries += 1
            if desc in seen_desc:
                desc = f"{desc} {rng.choice(['Grey', 'White', 'Type B', 'Mk II', 'Sz L', 'Sz XL', 'Std'])}"
            seen_desc.add(desc)
            if prof["items"] == "receipt":
                desc = _shorten(desc, rng, rng.choice([16, 18, 20, 22, 24]))
            elif rng.random() < prof["upper"] * 0.5:
                desc = desc.upper()
            qty = catalog.sample_qty(rng, it)
            if prof["items"] in ("receipt", "message") and qty > 60:
                qty = rng.randint(1, 12)
            rate = catalog.sample_price(rng, it.lo, it.hi)
            disc_pct = 0.0
            if disc_on and rng.random() < 0.6:
                disc_pct = rng.choice([2, 2.5, 3, 5, 5, 7.5, 10, 10, 12, 15])
            items.append(dict(description=desc, hsn=it.hsn, qty=qty, unit=it.unit, rate=rate,
                              gst_rate=it.rate_on(d, rate), disc_pct=disc_pct, disc_amt=0.0))
    for it in items:
        gross = round(it["qty"] * it["rate"], 2)
        it["gross"] = gross
        it["disc_amt"] = round(gross * it["disc_pct"] / 100, 2)
        it["amount"] = round(gross - it["disc_amt"], 2)
        if layout == "distributor":
            it["mrp"] = float(math.ceil(it["rate"] * rng.uniform(1.18, 1.6) / 5) * 5)
            it["batch"] = rng.choice(string.ascii_uppercase) + "".join(rng.choice(string.digits + string.ascii_uppercase) for _ in range(rng.randint(4, 6)))
            exp = d + dt.timedelta(days=rng.randint(200, 1100))
            it["exp"] = f"{exp.month:02d}/{str(exp.year)[2:]}"
            it["pack"] = rng.choice(["1x10", "1x15", "10x10", "1x1", "24x1", "12 Pcs", "6x1"])

    # --- taxes ------------------------------------------------------------------------------------
    groups_acc: dict[float, float] = defaultdict(float)
    for it in items:
        groups_acc[it["gst_rate"]] += it["amount"]
    groups = []
    for rate in sorted(groups_acc):
        tv = round(groups_acc[rate], 2)
        if intra:
            half = round(tv * rate / 200, 2)
            groups.append(dict(rate=rate, taxable=tv, cgst=half, sgst=half, igst=0.0))
        else:
            groups.append(dict(rate=rate, taxable=tv, cgst=0.0, sgst=0.0, igst=round(tv * rate / 100, 2)))
    taxable = round(sum(it["amount"] for it in items), 2)
    cgst = round(sum(g["cgst"] for g in groups), 2)
    sgst = round(sum(g["sgst"] for g in groups), 2)
    igst = round(sum(g["igst"] for g in groups), 2)
    unrounded = round(taxable + cgst + sgst + igst, 2)
    if rng.random() < prof["round"]:
        total = float(math.floor(unrounded + 0.5))
        round_off = round(total - unrounded, 2)
    else:
        total = unrounded
        round_off = 0.0

    # --- what is printed --------------------------------------------------------------------------
    hsn_printed = btype != "restaurant" and rng.random() < prof["hsn"]
    pos_printed = rng.random() < prof["pos"]
    date_printed = True
    buyer_printed = buyer_name is not None
    absent = []
    if rng.random() < ABSENT_RATE:
        cands = []
        if pos_printed:
            cands += ["place_of_supply"] * 4
        if hsn_printed:
            cands += ["hsn"] * 3
        if b2c and buyer_printed:
            cands += ["buyer_name"] * 2
        cands += ["invoice_date"]
        choice = rng.choice(cands)
        absent.append(choice)
        if choice == "place_of_supply":
            pos_printed = False
        elif choice == "hsn":
            hsn_printed = False
        elif choice == "buyer_name":
            buyer_printed = False
        elif choice == "invoice_date":
            date_printed = False
    if layout == "einvoice_kv":  # the e-invoice format always prints these
        pos_printed, date_printed, hsn_printed = True, True, True
        absent = [a for a in absent if a not in ("place_of_supply", "invoice_date", "hsn")]

    # --- traps ------------------------------------------------------------------------------------
    traps = dict(
        po=_trap_id(rng, "po", d), po_date=d - dt.timedelta(days=rng.randint(1, 45)),
        challan=_trap_id(rng, "challan", d), challan_date=d - dt.timedelta(days=rng.randint(0, 5)),
        due_date=d + dt.timedelta(days=rng.choice([7, 15, 30, 30, 45, 60])),
        eway=_trap_id(rng, "eway", d), vehicle=_trap_id(rng, "vehicle", d), lr=_trap_id(rng, "lr", d),
        transporter=pools.business(rng, "services").name,
        transporter_gstin=make_gstin(rng, NAME_TO_CODE[pools.state(rng)]),
        irn=_trap_id(rng, "irn", d), ack=_trap_id(rng, "ack", d),
        ack_date=d + dt.timedelta(days=rng.choice([0, 0, 0, 1, 2])),
        bank=pools.bank(rng), acno=_trap_id(rng, "acno", d), ifsc=_trap_id(rng, "ifsc", d),
        branch=rng.choice(pools.p["cities"][seller.state]),
        fssai=_trap_id(rng, "fssai", d), dl=_trap_id(rng, "dl", d), cin=_trap_id(rng, "cin", d),
        kot=_trap_id(rng, "kot", d), salesman=pools.person(rng),
        terms=rng.choice(["Immediate", "15 Days", "30 Days", "Credit 45 Days", "Advance", "Against Delivery"]),
        paid=round(total * rng.choice([0.25, 0.4, 0.5, 0.6]), 0),
        time=f"{rng.randint(9, 22):02d}:{rng.randint(0, 59):02d}",
        order_id=f"OD{rng.randint(10**12, 10**13 - 1)}",
    )

    return dict(
        layout=layout, style=prof["style"], btype=btype, date=d, number=_invoice_number(rng, d, seller.state),
        seller=seller, seller_name=seller_name, seller_gstin=seller_gstin,
        b2c=b2c, online=online, buyer=buyer, buyer_name=buyer_name, buyer_gstin=buyer_gstin,
        buyer_printed=buyer_printed, ship_to=ship_to, ship_gstin=ship_gstin,
        pos=pos, pos_printed=pos_printed, intra=intra, items=items, hsn_printed=hsn_printed,
        date_printed=date_printed, groups=groups, taxable=taxable, cgst=cgst, sgst=sgst, igst=igst,
        round_off=round_off, total=total, traps=traps, absent=absent,
    )


def target_of(inv: dict) -> dict:
    """Ground-truth JSON: only what the rendered text prints."""
    return canonical({
        "invoice_number": inv["number"],
        "invoice_date": inv["date"].isoformat() if inv["date_printed"] else None,
        "seller_name": inv["seller_name"],
        "seller_gstin": inv["seller_gstin"],
        "buyer_name": inv["buyer_name"] if inv["buyer_printed"] else None,
        "buyer_gstin": inv["buyer_gstin"],
        "place_of_supply": inv["pos"] if inv["pos_printed"] else None,
        "line_items": [
            {
                "description": it["description"],
                "hsn": it["hsn"] if inv["hsn_printed"] else None,
                "quantity": it["qty"],
                "rate": it["rate"],
                "gst_rate": it["gst_rate"],
                "amount": it["amount"],
            }
            for it in inv["items"]
        ],
        "taxable_value": inv["taxable"],
        "cgst": inv["cgst"],
        "sgst": inv["sgst"],
        "igst": inv["igst"],
        "total_amount": inv["total"],
    })


def label_noise_level(rng: random.Random, layout: str) -> float:
    if layout == "ocr_scrambled":
        return rng.uniform(0.04, 0.12)
    r = rng.random()
    if r < 0.8:
        return 0.0
    if r < 0.95:
        return rng.uniform(0.02, 0.06)
    return rng.uniform(0.07, 0.12)


def make_example(rng: random.Random, pools: EntityPools, layout: str, ocr_values: bool = False) -> dict:
    """One dataset record: text + target + metadata."""
    from .layouts import render  # local import: layouts imports generator constants

    inv = sample_invoice(rng, pools, layout)
    inv["label_noise"] = label_noise_level(rng, layout)
    text = render(inv, rng)
    if ocr_values:
        text = corrupt_values(text, rng, level=rng.uniform(0.01, 0.03))
    target = target_of(inv)
    return dict(
        style=inv["style"], layout=layout, seen_layout=layout not in HELD_OUT_LAYOUTS,
        n_items=len(inv["items"]), absent=inv["absent"], b2c=inv["b2c"], intra=inv["intra"],
        multi_rate=len(inv["groups"]) > 1, gst2=inv["date"] >= catalog.GST2_DATE,
        label_noise=round(inv["label_noise"], 3), ocr_values=ocr_values, text=text, target=target,
    )


def sample_layout(rng: random.Random, layouts: list[str]) -> str:
    return rng.choices(layouts, weights=[LAYOUT_WEIGHTS[l] for l in layouts])[0]
