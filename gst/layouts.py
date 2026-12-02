"""The 13 layout families that turn a sampled invoice into text (plan section 5).

Every renderer prints all values that the target JSON contains (taxable value, the aggregate CGST / SGST / IGST,
the total, ...) and never prints a value whose target is null (e.g. no "Place of Supply" line when
place_of_supply is null). Labels may get OCR-style noise; values never do (except in the OCR stress split, which
corrupts the whole text after rendering).
"""
from __future__ import annotations

import csv
import io
import random

from .formatting import (
    DATE_FORMATS, amount_in_words, fmt_date, fmt_number, fmt_pct, fmt_qty, noisy_label, whitespace_noise,
)
from .states import DISPLAY_SHORT, NAME_TO_CODE


# =========================================================================================================
# rendering context
# =========================================================================================================
class Ctx:
    def __init__(self, inv: dict, rng: random.Random):
        self.inv = inv
        self.rng = rng
        self.noise = inv.get("label_noise", 0.0)
        self.grouping = rng.choices(["indian", "western", "none"], weights=[72, 10, 18])[0]
        self.cur = rng.choice(["₹", "₹ ", "Rs.", "Rs. ", "Rs ", "INR ", "", ""])
        self.datefmt = rng.choice(DATE_FORMATS)
        self.pct_style = rng.choices(["plain", "fixed2", "space"], weights=[70, 20, 10])[0]
        self.cgst_name, self.sgst_name, self.igst_name = rng.choice([
            ("CGST", "SGST", "IGST"), ("Central Tax", "State Tax", "Integrated Tax"),
            ("Output CGST", "Output SGST", "Output IGST"), ("CGST", "SGST", "IGST"), ("C.G.S.T.", "S.G.S.T.", "I.G.S.T."),
        ])
        if self.cgst_name == "C.G.S.T." and rng.random() < 0.5:
            self.cgst_name, self.sgst_name, self.igst_name = "CGST", "SGST", "IGST"

    # labels ------------------------------------------------------------------------------------------
    def L(self, label: str) -> str:
        return noisy_label(label, self.rng, self.noise)

    def lab(self, *variants: str) -> str:
        return self.L(self.rng.choice(variants))

    def pick(self, options):
        return self.rng.choice(options)

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    # values ------------------------------------------------------------------------------------------
    def m(self, x: float, grouping: str | None = None) -> str:
        return fmt_number(x, grouping or self.grouping)

    def mc(self, x: float) -> str:
        return f"{self.cur}{self.m(x)}"

    def d(self, date) -> str:
        return fmt_date(date, self.datefmt)

    def q(self, x: float, style: str = "plain") -> str:
        return fmt_qty(x, style)

    def pct(self, r: float) -> str:
        return fmt_pct(r, self.pct_style)

    def signed(self, x: float) -> str:
        if x > 0:
            return self.pick(["+", "", "(+)"]) + self.m(x)
        if x < 0:
            return self.pick(["-", "(-)", "-"]) + self.m(-x)
        return self.m(0.0)

    def state_text(self, state: str) -> str:
        code = NAME_TO_CODE[state]
        disp = DISPLAY_SHORT.get(state, state) if self.chance(0.3) else state
        return self.pick([disp, f"{code}-{disp}", f"{disp} ({code})", f"{code} - {disp.upper()}", disp.upper(),
                          f"{disp}, Code: {code}"])

    def words(self, x: float) -> str:
        return amount_in_words(x, self.rng)


def center(s: str, w: int = 72) -> str:
    return s.center(w).rstrip()


def two_col(left: list[str], right: list[str], width: int = 52) -> list[str]:
    n = max(len(left), len(right))
    left = left + [""] * (n - len(left))
    right = right + [""] * (n - len(right))
    return [(l.ljust(width) + r).rstrip() for l, r in zip(left, right)]


# =========================================================================================================
# shared blocks
# =========================================================================================================
def seller_lines(ctx: Ctx, gst_labels=("GSTIN", "GSTIN/UIN", "GST No.", "GSTIN No", "GST IN"),
                 state_line=True, contact=True) -> list[str]:
    inv, s = ctx.inv, ctx.inv["seller"]
    out = [inv["seller_name"]] + list(s.address_lines)
    if state_line and ctx.chance(0.6):
        out.append(f"{ctx.lab('State Name', 'State')} : {s.state}, {ctx.L('Code')} : {NAME_TO_CODE[s.state]}")
    out.append(f"{ctx.lab(*gst_labels)}: {inv['seller_gstin']}")
    if s.entity == "company" and ctx.chance(0.25):
        out.append(f"{ctx.L('CIN')}: {inv['traps']['cin']}")
    if contact:
        if ctx.chance(0.6):
            out.append(f"{ctx.lab('Ph', 'Phone', 'Mob', 'Contact')}: {s.phone}")
        if s.email and ctx.chance(0.5):
            out.append(f"{ctx.lab('Email', 'E-Mail', 'E-mail')}: {s.email}")
    return out


def party_lines(ctx: Ctx, party, name, gstin, gst_label=None, state_line=True, phone=False) -> list[str]:
    out = [name] + list(party.address_lines)
    if state_line and ctx.chance(0.7):
        out.append(f"{ctx.lab('State Name', 'State')} : {party.state}, {ctx.L('Code')} : {NAME_TO_CODE[party.state]}")
    gl = gst_label or ctx.pick(["GSTIN", "GSTIN/UIN", "GST No.", "GSTIN No"])
    if gstin:
        out.append(f"{ctx.L(gl)}: {gstin}")
    elif ctx.chance(0.25):
        out.append(f"{ctx.L(gl)}: {ctx.pick(['Unregistered', 'URP', 'N/A', 'Not Registered'])}")
    if phone and party.phone and ctx.chance(0.6):
        out.append(f"{ctx.lab('Ph', 'Mobile', 'Contact No')}: {party.phone}")
    return out


def buyer_block(ctx: Ctx, title: str | None = None, **kw) -> list[str]:
    inv = ctx.inv
    if not inv["buyer_printed"] or inv["buyer"] is None:
        return []
    title = title or ctx.pick(["Bill To", "Billed To", "Buyer (Bill to)", "Details of Receiver (Billed to)",
                               "Sold To", "Customer", "Buyer"])
    return [ctx.L(title)] + party_lines(ctx, inv["buyer"], inv["buyer_name"], inv["buyer_gstin"], **kw)


def ship_block(ctx: Ctx, title: str | None = None) -> list[str]:
    inv = ctx.inv
    if inv["ship_to"] is None:
        return []
    title = title or ctx.pick(["Ship To", "Shipped To", "Consignee (Ship to)", "Details of Consignee (Shipped to)",
                               "Delivery Address"])
    return [ctx.L(title)] + party_lines(ctx, inv["ship_to"], inv["ship_to"].name, inv["ship_gstin"])


def number_line(ctx: Ctx, sep: str = ": ") -> str:
    label = ctx.lab("Invoice No", "Invoice No.", "Invoice Number", "Bill No", "Bill No.", "Inv #", "Invoice #",
                    "Doc No", "Inv. No.", "Tax Invoice No")
    return f"{label}{sep}{ctx.inv['number']}"


def date_line(ctx: Ctx, sep: str = ": ") -> str | None:
    if not ctx.inv["date_printed"]:
        return None
    label = ctx.lab("Invoice Date", "Date", "Dated", "Bill Date", "Inv Date", "Invoice Dt", "Doc Date")
    return f"{label}{sep}{ctx.d(ctx.inv['date'])}"


def pos_line(ctx: Ctx, sep: str = ": ") -> str | None:
    if not ctx.inv["pos_printed"]:
        return None
    label = ctx.lab("Place of Supply", "Place Of Supply", "POS", "Place of supply", "State of Supply",
                    "Supply State")
    return f"{label}{sep}{ctx.state_text(ctx.inv['pos'])}"


def trap_lines(ctx: Ctx, kinds: list[str], p: float = 0.5, sep: str = ": ") -> list[str]:
    t = ctx.inv["traps"]
    out = []
    for k in kinds:
        if not ctx.chance(p):
            continue
        if k == "po":
            out.append(f"{ctx.lab('PO No', 'Buyer Order No.', 'P.O. No.', 'Order No', 'PO Number')}{sep}{t['po']}")
            if ctx.chance(0.7):
                out.append(f"{ctx.lab('PO Date', 'Order Date', 'P.O. Date')}{sep}{ctx.d(t['po_date'])}")
        elif k == "challan":
            out.append(f"{ctx.lab('Challan No', 'Delivery Note', 'DC No', 'Delivery Challan No')}{sep}{t['challan']}")
            if ctx.chance(0.6):
                out.append(f"{ctx.lab('Challan Date', 'DC Date', 'Delivery Date')}{sep}{ctx.d(t['challan_date'])}")
        elif k == "due":
            out.append(f"{ctx.lab('Due Date', 'Payment Due', 'Due On')}{sep}{ctx.d(t['due_date'])}")
        elif k == "terms":
            out.append(f"{ctx.lab('Terms', 'Payment Terms', 'Mode/Terms of Payment')}{sep}{t['terms']}")
        elif k == "eway":
            out.append(f"{ctx.lab('E-Way Bill No', 'e-Way Bill No.', 'EWB No')}{sep}{t['eway']}")
        elif k == "vehicle":
            out.append(f"{ctx.lab('Vehicle No', 'Vehicle Number', 'Motor Vehicle No')}{sep}{t['vehicle']}")
        elif k == "transport":
            out.append(f"{ctx.lab('Transporter', 'Dispatched through', 'Transport')}{sep}{t['transporter']}")
            if ctx.chance(0.6):
                out.append(f"{ctx.lab('Transporter GSTIN', 'Transporter ID')}{sep}{t['transporter_gstin']}")
            if ctx.chance(0.5):
                out.append(f"{ctx.lab('LR No', 'GR No', 'Bilty No')}{sep}{t['lr']}")
        elif k == "reverse":
            out.append(f"{ctx.lab('Reverse Charge', 'Tax payable on reverse charge')}{sep}{ctx.pick(['No', 'N', 'NO'])}")
    return out


def bank_lines(ctx: Ctx, p: float = 0.6) -> list[str]:
    if not ctx.chance(p):
        return []
    t = ctx.inv["traps"]
    out = [ctx.lab("Bank Details", "Company's Bank Details", "Our Bank Details", "Payment Details")]
    out.append(f"{ctx.lab('Bank Name', 'Bank')}: {t['bank']}")
    out.append(f"{ctx.lab('A/c No.', 'Account No', 'A/C Number', 'Acct No')}: {t['acno']}")
    if ctx.chance(0.5):
        out.append(f"{ctx.lab('Branch & IFS Code', 'Branch/IFSC')}: {t['branch']} & {t['ifsc']}")
    else:
        out.append(f"{ctx.L('IFSC')}: {t['ifsc']}")
    return out


def tax_rows(ctx: Ctx, with_totals: bool | None = None, show_zero: float = 0.15) -> list[tuple[str, float]]:
    """Tax lines. Per-rate lines when the invoice mixes rates, always followed by the aggregates
    (unless with_totals=False, used when an HSN / rate summary table already prints them)."""
    inv = ctx.inv
    groups = inv["groups"]
    multi = len(groups) > 1
    rows: list[tuple[str, float]] = []
    fmt = ctx.pick(["{n} @ {r}", "{n} @{r}", "{n} ({r})", "{n} {r}", "Add: {n} @ {r}", "{n}{ri} ({r})"])
    tot = ctx.pick(["Total {n}", "{n} Total", "Total {n} Amount", "{n}"])

    def label(name, r):
        ri = str(int(r)) if float(r).is_integer() else f"{r:g}"
        return ctx.L(fmt.format(n=name, r=ctx.pct(r), ri=ri))

    if inv["intra"]:
        if multi:
            for g in groups:
                rows.append((label(ctx.cgst_name, g["rate"] / 2), g["cgst"]))
                rows.append((label(ctx.sgst_name, g["rate"] / 2), g["sgst"]))
            if with_totals is not False:
                rows.append((ctx.L(tot.format(n=ctx.cgst_name)), inv["cgst"]))
                rows.append((ctx.L(tot.format(n=ctx.sgst_name)), inv["sgst"]))
        else:
            r = groups[0]["rate"] if groups else 0
            rows.append((label(ctx.cgst_name, r / 2), inv["cgst"]))
            rows.append((label(ctx.sgst_name, r / 2), inv["sgst"]))
        if ctx.chance(show_zero):
            rows.append((ctx.L(ctx.igst_name), 0.0))
    else:
        if multi:
            for g in groups:
                rows.append((label(ctx.igst_name, g["rate"]), g["igst"]))
            if with_totals is not False:
                rows.append((ctx.L(tot.format(n=ctx.igst_name)), inv["igst"]))
        else:
            r = groups[0]["rate"] if groups else 0
            rows.append((label(ctx.igst_name, r), inv["igst"]))
        if ctx.chance(show_zero):
            rows.insert(0, (ctx.L(ctx.cgst_name), 0.0))
            rows.insert(1, (ctx.L(ctx.sgst_name), 0.0))
    return rows


def taxable_label(ctx: Ctx) -> str:
    return ctx.lab("Taxable Value", "Sub Total", "Total Taxable Value", "Taxable Amount", "Subtotal",
                   "Net Taxable Value", "Total Before Tax", "Taxable Amt")


def total_label(ctx: Ctx) -> str:
    return ctx.lab("Grand Total", "Total", "Invoice Total", "Net Amount", "Total Amount", "Amount Payable",
                   "Invoice Value", "Total Invoice Value", "Net Payable", "Total Amount After Tax")


def round_row(ctx: Ctx, p_zero: float = 0.3) -> list[tuple[str, str]]:
    ro = ctx.inv["round_off"]
    if ro == 0 and not ctx.chance(p_zero):
        return []
    return [(ctx.lab("Round Off", "Rounding", "R/O", "Round off (+/-)", "Rounded Off", "Less: Round Off"),
             ctx.signed(ro))]


def summary_rows(ctx: Ctx, tax_totals: bool | None = None, currency_total=True) -> list[tuple[str, str]]:
    """(label, formatted value) rows: taxable, taxes, round-off, total."""
    inv = ctx.inv
    rows = [(taxable_label(ctx), ctx.m(inv["taxable"]))]
    rows += [(l, ctx.m(v)) for l, v in tax_rows(ctx, tax_totals)]
    rows += round_row(ctx)
    rows.append((total_label(ctx), ctx.mc(inv["total"]) if currency_total else ctx.m(inv["total"])))
    return rows


def kv(rows, sep=": ", align=False, indent=0) -> list[str]:
    if not rows:
        return []
    w = max(len(l) for l, _ in rows) if align else 0
    pad = " " * indent
    return [f"{pad}{l.ljust(w) if align else l}{sep}{v}" for l, v in rows]


def receipt_row(label: str, value: str, width: int) -> str:
    """Label left, value right-aligned on a receipt of the given width (never truncates)."""
    return label + " " + value.rjust(max(1, width - len(label) - 1))


def right_rows(rows, width: int = 72) -> list[str]:
    if not rows:
        return []
    lw = max(len(l) for l, _ in rows)
    vw = max(len(v) for _, v in rows)
    return [(f"{l.rjust(lw)}  {v.rjust(vw)}").rjust(width) for l, v in rows]


# ---------------------------------------------------------------------------------------------------------
# tables
# ---------------------------------------------------------------------------------------------------------
def make_table(headers: list[str], rows: list[list[str]], aligns: list[str], style: str) -> list[str]:
    widths = [max([len(h)] + [len(r[i]) for r in rows]) for i, h in enumerate(headers)]

    def fmt_row(cells):
        out = []
        for c, w, a in zip(cells, widths, aligns):
            out.append(c.rjust(w) if a == "r" else c.ljust(w))
        return out

    if style == "tab":
        return ["\t".join(headers)] + ["\t".join(r) for r in rows]
    if style in ("pipe", "md"):
        lines = ["| " + " | ".join(fmt_row(headers)) + " |"]
        if style == "md":
            lines.append("|" + "|".join("-" * (w + 2) for w in widths) + "|")
        lines += ["| " + " | ".join(fmt_row(r)) + " |" for r in rows]
        return lines
    gap = "  " if style == "space" else "   "
    lines = [gap.join(fmt_row(headers)).rstrip()]
    total_w = sum(widths) + len(gap) * (len(widths) - 1)
    if style == "dash":
        lines.insert(0, "-" * total_w)
        lines.append("-" * total_w)
    lines += [gap.join(fmt_row(r)).rstrip() for r in rows]
    if style == "dash":
        lines.append("-" * total_w)
    return lines


def line_tax(inv: dict, it: dict) -> tuple[float, float, float]:
    r = it["gst_rate"]
    if inv["intra"]:
        h = round(it["amount"] * r / 200, 2)
        return h, h, 0.0
    return 0.0, 0.0, round(it["amount"] * r / 100, 2)


COLS = {
    # key: (header variants, align)
    "sl": (["Sl", "Sl No", "S.No", "#", "Sr", "Sr.", "No."], "r"),
    "desc": (["Description", "Description of Goods", "Item", "Item & Description", "Particulars", "Product",
              "Item Description", "Description of Goods/Services"], "l"),
    "hsn": (["HSN", "HSN/SAC", "HSN Code", "HSN / SAC", "SAC/HSN"], "l"),
    "qty": (["Qty", "Quantity", "Qty.", "QTY"], "r"),
    "unit": (["Unit", "UOM", "per", "Per"], "l"),
    "rate": (["Rate", "Unit Price", "Price", "Rate/Unit", "Rate (Rs)", "Unit Rate"], "r"),
    "disc_pct": (["Disc %", "Disc.%", "Discount %", "Dis%"], "r"),
    "disc_amt": (["Disc", "Discount", "Disc Amt", "Less Disc"], "r"),
    "amount": (["Amount", "Taxable Value", "Taxable Amt", "Taxable Amount", "Value", "Net Amount"], "r"),
    "gst_pct": (["GST %", "GST Rate", "Tax %", "GST%", "Tax Rate"], "r"),
    "cgst_amt": (["CGST", "CGST Amt", "Central Tax"], "r"),
    "sgst_amt": (["SGST", "SGST Amt", "State Tax"], "r"),
    "igst_amt": (["IGST", "IGST Amt", "Integrated Tax"], "r"),
    "line_total": (["Total", "Line Total", "Amount (incl. GST)", "Total Amt", "Net Amt"], "r"),
    "mrp": (["MRP", "M.R.P."], "r"),
    "batch": (["Batch", "Batch No"], "l"),
    "exp": (["Exp", "Expiry", "Exp. Dt"], "l"),
    "pack": (["Pack", "Packing"], "l"),
}


def cell(ctx: Ctx, key: str, i: int, it: dict, qstyle: str = "plain", unit_in_qty: bool = False) -> str:
    inv = ctx.inv
    if key == "sl":
        return str(i + 1)
    if key == "desc":
        return it["description"]
    if key == "hsn":
        return it["hsn"] or ""
    if key == "qty":
        q = ctx.q(it["qty"], qstyle)
        return f"{q} {it['unit']}" if unit_in_qty and it["unit"] else q
    if key == "unit":
        return it["unit"]
    if key == "rate":
        return ctx.m(it["rate"])
    if key == "disc_pct":
        return fmt_pct(it["disc_pct"], "bare") if it["disc_pct"] else ""
    if key == "disc_amt":
        return ctx.m(it["disc_amt"]) if it["disc_amt"] else ""
    if key == "amount":
        return ctx.m(it["amount"])
    if key == "gst_pct":
        return ctx.pct(it["gst_rate"])
    if key in ("cgst_amt", "sgst_amt", "igst_amt"):
        c, s, g = line_tax(inv, it)
        return ctx.m({"cgst_amt": c, "sgst_amt": s, "igst_amt": g}[key])
    if key == "line_total":
        c, s, g = line_tax(inv, it)
        return ctx.m(it["amount"] + c + s + g)
    if key in ("mrp",):
        return ctx.m(it["mrp"])
    if key in ("batch", "exp", "pack"):
        return it.get(key, "")
    raise KeyError(key)


def items_table(ctx: Ctx, keys: list[str], style: str, qstyle: str = "plain", unit_in_qty: bool = False,
                headers: dict | None = None) -> list[str]:
    inv = ctx.inv
    keys = [k for k in keys if not (k == "hsn" and not inv["hsn_printed"])]
    if inv["hsn_printed"] and "hsn" not in keys:  # the target has HSN codes, so the text must show them
        keys.insert(keys.index("desc") + 1 if "desc" in keys else 0, "hsn")
    if len(inv["groups"]) > 1 and "gst_pct" not in keys:  # mixed rates: each line's rate must be readable
        keys.insert(keys.index("amount") if "amount" in keys else len(keys), "gst_pct")
    if not any(it["disc_pct"] for it in inv["items"]):
        keys = [k for k in keys if k not in ("disc_pct", "disc_amt")]
    if inv["intra"]:
        keys = [k for k in keys if k != "igst_amt"]
    else:
        keys = [k for k in keys if k not in ("cgst_amt", "sgst_amt")]
    hdrs = [ctx.L((headers or {}).get(k) or ctx.pick(COLS[k][0])) for k in keys]
    aligns = [COLS[k][1] for k in keys]
    rows = [[cell(ctx, k, i, it, qstyle, unit_in_qty) for k in keys] for i, it in enumerate(inv["items"])]
    return make_table(hdrs, rows, aligns, style)


def rate_summary(ctx: Ctx, by_hsn: bool, style: str) -> list[str]:
    """HSN-wise (or rate-wise) tax summary table with a total row that prints the aggregate taxes."""
    inv = ctx.inv
    acc: dict = {}
    for it in inv["items"]:
        key = (it["hsn"], it["gst_rate"]) if by_hsn else (None, it["gst_rate"])
        acc[key] = round(acc.get(key, 0.0) + it["amount"], 2)
    rows = []
    for (hsn, r), tv in sorted(acc.items(), key=lambda kv_: (kv_[0][1], kv_[0][0] or "")):
        if inv["intra"]:
            h = round(tv * r / 200, 2)
            row = [hsn or ctx.pct(r), ctx.m(tv), ctx.pct(r / 2), ctx.m(h), ctx.pct(r / 2), ctx.m(h), ctx.m(2 * h)]
        else:
            g = round(tv * r / 100, 2)
            row = [hsn or ctx.pct(r), ctx.m(tv), ctx.pct(r), ctx.m(g), ctx.m(g)]
        rows.append(row)
    first = ctx.pick(["HSN/SAC", "HSN", "HSN Code"]) if by_hsn else ctx.pick(["GST Rate", "Tax Rate", "GST %"])
    if inv["intra"]:
        hdr = [first, "Taxable Value", "CGST Rate", "CGST Amount", "SGST Rate", "SGST Amount", "Total Tax"]
        total = [ctx.L("Total"), ctx.m(inv["taxable"]), "", ctx.m(inv["cgst"]), "", ctx.m(inv["sgst"]),
                 ctx.m(inv["cgst"] + inv["sgst"])]
    else:
        hdr = [first, "Taxable Value", "IGST Rate", "IGST Amount", "Total Tax"]
        total = [ctx.L("Total"), ctx.m(inv["taxable"]), "", ctx.m(inv["igst"]), ctx.m(inv["igst"])]
    hdr = [ctx.L(h) for h in hdr]
    aligns = ["l"] + ["r"] * (len(hdr) - 1)
    return make_table(hdr, rows + [total], aligns, style)


# =========================================================================================================
# 1. tally_classic (standard)
# =========================================================================================================
def r_tally(inv: dict, ctx: Ctx) -> str:
    out = [center(ctx.L(ctx.pick(["TAX INVOICE", "Tax Invoice", "TAX INVOICE (ORIGINAL FOR RECIPIENT)", "INVOICE"])))]
    if ctx.chance(0.3):
        out.append(center(ctx.L("(ORIGINAL FOR RECIPIENT)")))
    out.append("")
    out += seller_lines(ctx, gst_labels=("GSTIN/UIN", "GSTIN"))
    out.append("")
    meta = [number_line(ctx, " : ")]
    dl = date_line(ctx, " : ")
    if dl:
        meta.append(dl)
    meta += trap_lines(ctx, ["challan", "terms", "po", "transport", "vehicle", "eway"], p=0.45, sep=" : ")
    if ctx.chance(0.5):
        out += meta
    else:  # Tally's boxed grid printed as label / value pairs side by side
        pairs = [m.split(" : ", 1) for m in meta]
        for a, b in zip(pairs[0::2], pairs[1::2] + [None]):
            left = f"{a[0]}".ljust(28) + (f"{b[0]}" if b else "")
            right = f"{a[1]}".ljust(28) + (f"{b[1]}" if b else "")
            out += [left.rstrip(), right.rstrip()]
    out.append("")
    if inv["ship_to"] is not None:
        out += ship_block(ctx, ctx.pick(["Consignee (Ship to)", "Consignee"]))
        out.append("")
    out += buyer_block(ctx, ctx.pick(["Buyer (Bill to)", "Buyer", "Buyer (if other than consignee)"]))
    p = pos_line(ctx, " : ")
    if p:
        out.append(p)
    out.append("")

    keys = ["sl", "desc", "hsn", "qty", "rate", "unit", "disc_pct", "amount"]
    style = ctx.pick(["space", "dash", "pipe"])
    qstyle = ctx.pick(["plain", "fixed3", "fixed2"])
    out += items_table(ctx, keys, style, qstyle, unit_in_qty=ctx.chance(0.5),
                       headers={"desc": ctx.pick(["Description of Goods", "Particulars", "Description of Goods and Services"]),
                                "unit": "per", "hsn": "HSN/SAC"})
    has_summary = ctx.chance(0.85)
    rows = []
    if ctx.chance(0.6) or not has_summary:
        rows.append((taxable_label(ctx), ctx.m(inv["taxable"])))
    rows += [(l, ctx.m(v)) for l, v in tax_rows(ctx, with_totals=not has_summary)]
    rows += round_row(ctx)
    total_qty = sum(it["qty"] for it in inv["items"])
    tq = f"   {ctx.q(total_qty)} {inv['items'][0]['unit']}" if ctx.chance(0.4) and len({it['unit'] for it in inv['items']}) == 1 else ""
    rows.append((ctx.L("Total") + tq, ctx.mc(inv["total"])))
    out += right_rows(rows)
    out.append("")
    out.append(ctx.L("Amount Chargeable (in words)") + ctx.pick(["", "    E. & O.E"]))
    out.append(ctx.words(inv["total"]))
    out.append("")
    if has_summary:
        out += rate_summary(ctx, by_hsn=inv["hsn_printed"], style=ctx.pick(["space", "pipe", "dash"]))
        if ctx.chance(0.5):
            tax_total = inv["cgst"] + inv["sgst"] + inv["igst"]
            out.append(f"{ctx.L('Tax Amount (in words)')} : {ctx.words(tax_total)}")
        out.append("")
    out += bank_lines(ctx, 0.6)
    if ctx.chance(0.6):
        out += ["", ctx.L("Declaration"),
                "We declare that this invoice shows the actual price of the goods described and that all "
                "particulars are true and correct."]
    out += ["", f"for {inv['seller_name']}", "", ctx.L("Authorised Signatory")]
    if ctx.chance(0.5):
        out += ["", center(ctx.pick(["This is a Computer Generated Invoice", "SUBJECT TO LOCAL JURISDICTION"]))]
    return "\n".join(out)


# =========================================================================================================
# 2. modern_table (standard)
# =========================================================================================================
def r_modern(inv: dict, ctx: Ctx) -> str:
    out = []
    head = seller_lines(ctx)
    title = ctx.L(ctx.pick(["TAX INVOICE", "INVOICE", "GST INVOICE", "Tax Invoice"]))
    if ctx.chance(0.5):
        out += [title, ""] + head
    else:
        out += head + ["", title]
    out.append("")
    meta = [number_line(ctx)]
    dl = date_line(ctx)
    if dl:
        meta.append(dl)
    meta += trap_lines(ctx, ["due", "terms", "po"], p=0.45)
    p = pos_line(ctx)
    if p:
        meta.append(p)
    meta += trap_lines(ctx, ["reverse"], p=0.3)
    ctx.rng.shuffle(meta)
    out += meta + [""]
    bill = buyer_block(ctx, ctx.pick(["Bill To", "Billed To", "Customer Details", "Bill To:"]), phone=True)
    ship = ship_block(ctx, ctx.pick(["Ship To", "Shipping Address", "Ship To:"]))
    if bill and ship and ctx.chance(0.5):
        out += two_col(bill, ship, width=44)
    else:
        out += bill + ([""] if bill and ship else []) + ship
    out.append("")
    template = ctx.pick([
        ["sl", "desc", "hsn", "qty", "rate", "disc_pct", "amount", "gst_pct", "cgst_amt", "sgst_amt", "igst_amt", "line_total"],
        ["sl", "desc", "qty", "unit", "rate", "disc_amt", "gst_pct", "amount"],
        ["sl", "desc", "hsn", "rate", "qty", "amount"],
        ["desc", "hsn", "qty", "rate", "gst_pct", "amount", "line_total"],
        ["sl", "desc", "hsn", "gst_pct", "qty", "rate", "disc_pct", "amount"],
    ])
    if "gst_pct" not in template and len(inv["groups"]) > 1:
        template = template[:-1] + ["gst_pct", template[-1]]
    if "gst_pct" not in template and ctx.chance(0.5):
        template.insert(-1, "gst_pct")
    headers = {"amount": ctx.pick(["Taxable Value", "Taxable Amt", "Taxable Amount"])} if "line_total" in template else None
    out += items_table(ctx, template, ctx.pick(["pipe", "md", "space", "dash"]), headers=headers)
    out.append("")
    rows = summary_rows(ctx)
    paid = inv["traps"]["paid"]
    if ctx.chance(0.1) and 0 < paid < inv["total"]:
        rows.append((ctx.lab("Payment Made", "Amount Paid", "Advance Received"), f"(-) {ctx.m(paid)}"))
        rows.append((ctx.lab("Balance Due", "Amount Due"), ctx.mc(inv["total"] - paid)))
    out += right_rows(rows, 76) if ctx.chance(0.5) else kv(rows, align=True)
    if ctx.chance(0.6):
        out += ["", f"{ctx.lab('Total In Words', 'Amount in Words', 'In Words')}: {ctx.words(inv['total'])}"]
    out += [""] + bank_lines(ctx, 0.5)
    if ctx.chance(0.5):
        out += ["", ctx.L("Terms & Conditions"),
                ctx.pick(["1. Goods once sold will not be taken back.", "Payment within 30 days of invoice date.",
                          "Interest @18% p.a. will be charged on overdue bills."])]
    out += ["", ctx.pick([f"For {inv['seller_name']}", "Authorized Signature", "Authorised Signatory"])]
    return "\n".join(out)


# =========================================================================================================
# 3. service_invoice (standard)
# =========================================================================================================
def r_service(inv: dict, ctx: Ctx) -> str:
    s = inv["seller"]
    out = [inv["seller_name"]] + list(s.address_lines)
    out.append(f"{ctx.lab('GSTIN', 'GST Registration No', 'GST No')}: {inv['seller_gstin']}")
    if ctx.chance(0.5):
        out.append(f"{ctx.L('PAN')}: {inv['seller_gstin'][2:12]}")
    if s.email:
        out.append(f"{ctx.lab('Email', 'E-mail')}: {s.email}")
    out += ["", center(ctx.L(ctx.pick(["TAX INVOICE", "INVOICE", "Tax Invoice"])), 60), ""]
    meta = [number_line(ctx)]
    dl = date_line(ctx)
    if dl:
        meta.append(dl)
    if ctx.chance(0.5):
        a = inv["date"].replace(day=1)
        meta.append(f"{ctx.lab('Service Period', 'Period', 'Billing Period')}: {ctx.d(a)} to {ctx.d(inv['traps']['due_date'])}")
    meta += trap_lines(ctx, ["po", "due", "reverse"], p=0.4)
    out += meta + [""]
    out += buyer_block(ctx, ctx.pick(["Client", "Bill To", "To", "Billed To", "Customer"]))
    p = pos_line(ctx)
    if p:
        out.append(p)
    out.append("")
    if ctx.chance(0.6):
        keys = ctx.pick([["sl", "desc", "hsn", "qty", "rate", "amount"], ["sl", "desc", "hsn", "amount"],
                         ["desc", "hsn", "qty", "unit", "rate", "gst_pct", "amount"]])
        if "qty" not in keys and any(it["qty"] != 1 for it in inv["items"]):
            keys = ["sl", "desc", "hsn", "qty", "rate", "amount"]
        out += items_table(ctx, keys, ctx.pick(["pipe", "space", "dash", "md"]),
                           headers={"desc": ctx.pick(["Description of Service", "Particulars", "Service Description"]),
                                    "hsn": ctx.pick(["SAC", "SAC Code", "HSN/SAC"]),
                                    "qty": ctx.pick(["Qty", "Hours", "Units", "Qty/Hrs"])})
    else:
        for i, it in enumerate(inv["items"]):
            sac = f" ({ctx.L('SAC')} {it['hsn']})" if inv["hsn_printed"] else ""
            out.append(f"{i + 1}. {it['description']}{sac}: {ctx.q(it['qty'])} {it['unit']} x {ctx.m(it['rate'])} "
                       f"= {ctx.m(it['amount'])}" + (f" [GST {ctx.pct(it['gst_rate'])}]" if len(inv["groups"]) > 1 or ctx.chance(0.5) else ""))
    out.append("")
    out += kv(summary_rows(ctx), align=ctx.chance(0.6))
    if ctx.chance(0.6):
        out.append(f"{ctx.lab('Amount in words', 'In Words')}: {ctx.words(inv['total'])}")
    out += [""] + bank_lines(ctx, 0.75)
    out += ["", ctx.pick(["Thank you for your business.", "Kindly make the payment within 15 days.",
                          "Payment by NEFT/RTGS only."]), "", f"For {inv['seller_name']}", ctx.L("Authorised Signatory")]
    return "\n".join(out)


# =========================================================================================================
# 4. distributor (standard): MRP / batch / expiry columns
# =========================================================================================================
def r_distributor(inv: dict, ctx: Ctx) -> str:
    t = inv["traps"]
    out = [center(inv["seller_name"], 80)]
    out += [center(", ".join(inv["seller"].address_lines), 80)]
    line = f"{ctx.lab('GSTIN', 'GST No')}: {inv['seller_gstin']}"
    if inv["btype"] == "pharma":
        line += f"   {ctx.lab('D.L. No', 'DL No')}: {t['dl']}"
    else:
        line += f"   {ctx.L('FSSAI')}: {t['fssai']}"
    out += [center(line, 80), center(ctx.L(ctx.pick(["GST INVOICE", "TAX INVOICE", "CREDIT INVOICE", "CASH/CREDIT BILL"])), 80), ""]
    left = buyer_block(ctx, ctx.pick(["To", "Party", "Retailer", "Bill To"]), phone=True)
    if inv["btype"] == "pharma" and left and ctx.chance(0.6):
        left.append(f"{ctx.lab('D.L. No', 'DL No')}: {inv['traps']['dl'][:-2]}{ctx.rng.randint(10, 99)}")
    right = [number_line(ctx)]
    dl = date_line(ctx)
    if dl:
        right.append(dl)
    if ctx.chance(0.6):
        right.append(f"{ctx.lab('Salesman', 'S/Man', 'Sales Rep')}: {t['salesman']}")
    if ctx.chance(0.4):
        right.append(f"{ctx.lab('Route', 'Beat')}: {ctx.pick(['R1', 'R2', 'Beat 4', 'City-East', 'Market-2'])}")
    p = pos_line(ctx)
    if p:
        right.append(p)
    out += two_col(left, right, 46) + [""]
    keys = ctx.pick([
        ["sl", "desc", "pack", "hsn", "batch", "exp", "mrp", "qty", "rate", "disc_pct", "amount", "gst_pct", "line_total"],
        ["sl", "hsn", "desc", "pack", "batch", "exp", "qty", "mrp", "rate", "disc_pct", "gst_pct", "amount"],
        ["desc", "batch", "exp", "hsn", "mrp", "rate", "qty", "disc_amt", "amount", "gst_pct", "cgst_amt", "sgst_amt", "igst_amt", "line_total"],
    ])
    headers = {"rate": ctx.pick(["Rate", "PTR", "Rate/Unit", "Net Rate"]),
               "amount": ctx.pick(["Taxable", "Taxable Amt", "Taxable Value"]),
               "line_total": ctx.pick(["Amount", "Net Amt", "Total"])}
    out += items_table(ctx, keys, ctx.pick(["space", "dash", "pipe"]), headers=headers)
    out.append("")
    gross = round(sum(it["gross"] for it in inv["items"]), 2)
    disc = round(sum(it["disc_amt"] for it in inv["items"]), 2)
    rows = []
    if disc and ctx.chance(0.8):
        rows += [(ctx.lab("Gross Amt", "Gross Amount", "Total Gross"), ctx.m(gross)),
                 (ctx.lab("Less Discount", "Discount", "Trade Discount"), ctx.m(disc))]
    rows += summary_rows(ctx, tax_totals=True)
    out += right_rows(rows, 80)
    if ctx.chance(0.7):
        out += [""] + rate_summary(ctx, by_hsn=False, style=ctx.pick(["space", "pipe"]))
    out += ["", ctx.words(inv["total"]) if ctx.chance(0.6) else "",
            ctx.pick(["Goods once sold will not be taken back or exchanged.", "Subject to local jurisdiction.",
                      "E.& O.E."]), f"For {inv['seller_name']}"]
    return "\n".join(l for l in out if l is not None)


# =========================================================================================================
# 5. two_column (standard, held out): pdftotext -layout style
# =========================================================================================================
def r_two_column(inv: dict, ctx: Ctx) -> str:
    left = [inv["seller_name"]] + list(inv["seller"].address_lines)
    left.append(f"{ctx.lab('GSTIN', 'GST No.')} : {inv['seller_gstin']}")
    left.append(f"{ctx.L('State')} : {inv['seller'].state} ({NAME_TO_CODE[inv['seller'].state]})")
    right = [ctx.L(ctx.pick(["TAX INVOICE", "INVOICE"])), number_line(ctx, " : ")]
    dl = date_line(ctx, " : ")
    if dl:
        right.append(dl)
    right += trap_lines(ctx, ["po", "challan", "eway"], p=0.4, sep=" : ")
    p = pos_line(ctx, " : ")
    if p:
        right.append(p)
    out = two_col(left, right, 56) + [""]
    bill = buyer_block(ctx, ctx.pick(["Billed To", "Bill To Party", "Buyer"]))
    ship = ship_block(ctx, ctx.pick(["Shipped To", "Ship To Party", "Consignee"]))
    out += two_col(bill, ship, 56) + [""]
    keys = ctx.pick([["sl", "desc", "hsn", "qty", "unit", "rate", "disc_pct", "amount"],
                     ["desc", "hsn", "qty", "rate", "gst_pct", "amount"],
                     ["sl", "desc", "hsn", "gst_pct", "qty", "rate", "disc_amt", "amount"]])
    if len(inv["groups"]) > 1 and "gst_pct" not in keys:
        keys.insert(-1, "gst_pct")
    out += items_table(ctx, keys, "space",
                       headers={"desc": "Particulars", "qty": "Qty.", "rate": "Unit Rate", "amount": "Value"})
    out.append("")
    out += right_rows(summary_rows(ctx), 96)
    out += ["", f"{ctx.pick(['Rupees', 'Amount in words :', 'In words:'])} {ctx.words(inv['total'])}"]
    out += [""] + two_col(bank_lines(ctx, 0.6), ["", f"For {inv['seller_name']}", "", "Authorised Signatory"], 56)
    return "\n".join(out)


# =========================================================================================================
# 6. einvoice_kv (key_value): GST e-invoice portal print
# =========================================================================================================
def r_einvoice(inv: dict, ctx: Ctx) -> str:
    t = inv["traps"]
    out = [ctx.L(ctx.pick(["e-Invoice", "E-INVOICE", "Tax Invoice (e-Invoice)"])), ""]
    out.append(f"{ctx.L('IRN')} : {t['irn']}")
    out.append(f"{ctx.lab('Ack No.', 'Ack No', 'Acknowledgement No')} : {t['ack']}")
    out.append(f"{ctx.lab('Ack Date', 'Ack Dt', 'Acknowledgement Date')} : {ctx.d(t['ack_date'])} {t['time']}")
    out += ["", ctx.L(ctx.pick(["1. e-Invoice Details", "Document Details", "1. Document Details"]))]
    rows = [
        (ctx.lab("Document Type", "Doc Type"), ctx.pick(["Tax Invoice", "INV", "Regular Tax Invoice"])),
        (ctx.lab("Supply Type", "Supply Type Code"), ctx.pick(["B2B", "Business to Business"])),
        (ctx.lab("Document No", "Doc No", "Document Number", "Invoice No"), inv["number"]),
        (ctx.lab("Document Date", "Doc Date", "Doc Dt", "Invoice Date"), ctx.d(inv["date"])),
        (ctx.lab("Place of Supply", "POS"), ctx.state_text(inv["pos"])),
    ]
    if ctx.chance(0.5):
        rows.append((ctx.L("IGST applicable despite Supplier and Recipient located in same State"), "No"))
    if ctx.chance(0.3):
        rows.append((ctx.L("Reverse Charge"), "No"))
    out += kv(rows, " : ", align=ctx.chance(0.6))
    out += ["", ctx.L(ctx.pick(["2. Party Details", "Party Details"]))]
    for title, party, name, gstin in (
        (ctx.pick(["Supplier", "Seller Details", "Supplier Details"]), inv["seller"], inv["seller_name"], inv["seller_gstin"]),
        (ctx.pick(["Recipient", "Buyer Details", "Recipient Details"]), inv["buyer"], inv["buyer_name"], inv["buyer_gstin"]),
    ):
        out.append(ctx.L(title) + ":")
        prow = [(ctx.L("GSTIN"), gstin), (ctx.lab("Legal Name", "Name", "Trade Name"), name),
                (ctx.L("Address"), ", ".join(party.address_lines)),
                (ctx.lab("State Code", "State"), f"{NAME_TO_CODE[party.state]} ({party.state})")]
        out += kv(prow, " : ", indent=2)
    if inv["ship_to"] is not None:
        out.append(ctx.L(ctx.pick(["Ship To", "Shipping Details"])) + ":")
        srow = [(ctx.lab("Legal Name", "Name"), inv["ship_to"].name), (ctx.L("Address"), ", ".join(inv["ship_to"].address_lines))]
        if inv["ship_gstin"]:
            srow.insert(0, (ctx.L("GSTIN"), inv["ship_gstin"]))
        out += kv(srow, " : ", indent=2)
    out += ["", ctx.L(ctx.pick(["3. Details of Goods / Services", "Item Details", "3. Item Details"]))]
    if ctx.chance(0.5):
        keys = ["sl", "desc", "hsn", "qty", "unit", "rate", "disc_amt", "amount", "gst_pct", "line_total"]
        out += items_table(ctx, keys, ctx.pick(["pipe", "space"]),
                           headers={"desc": "Item Description", "hsn": "HSN Code", "rate": "Unit Price (Rs)",
                                    "disc_amt": "Discount (Rs)", "amount": "Taxable Amount (Rs)",
                                    "gst_pct": "Tax Rate (GST %)", "line_total": "Total (Rs)"})
    else:
        for i, it in enumerate(inv["items"]):
            c, s_, g = line_tax(inv, it)
            out.append(f"{ctx.L('Item')} {i + 1}:")
            irow = [(ctx.lab("Description", "Product Description"), it["description"]),
                    (ctx.lab("HSN Code", "HSN"), it["hsn"]), (ctx.L("Quantity"), f"{ctx.q(it['qty'])} {it['unit']}"),
                    (ctx.lab("Unit Price", "Rate"), ctx.m(it["rate"]))]
            if it["disc_amt"]:
                irow.append((ctx.L("Discount"), ctx.m(it["disc_amt"])))
            irow += [(ctx.lab("Taxable Amount", "Assessable Value"), ctx.m(it["amount"])),
                     (ctx.lab("GST Rate", "Tax Rate"), ctx.pct(it["gst_rate"])),
                     (ctx.lab("Total Item Value", "Item Total"), ctx.m(it["amount"] + c + s_ + g))]
            out += kv(irow, " : ", indent=2)
    out += ["", ctx.L(ctx.pick(["4. Value Details", "Value Details"]))]
    vals = [("Tax'ble Amt", inv["taxable"]), ("CGST Amt", inv["cgst"]), ("SGST Amt", inv["sgst"]),
            ("IGST Amt", inv["igst"]), ("CESS Amt", 0.0), ("State CESS Amt", 0.0), ("Round off Amt", inv["round_off"]),
            ("Tot Inv. Amt", inv["total"])]
    if ctx.chance(0.5):
        out += make_table([ctx.L(v[0]) for v in vals], [[ctx.m(v[1]) for v in vals]], ["r"] * len(vals),
                          ctx.pick(["pipe", "space"]))
    else:
        names = {"Tax'ble Amt": "Taxable Value", "CGST Amt": "CGST Amount", "SGST Amt": "SGST Amount",
                 "IGST Amt": "IGST Amount", "CESS Amt": "Cess Amount", "State CESS Amt": "State Cess",
                 "Round off Amt": "Round Off", "Tot Inv. Amt": "Total Invoice Value"}
        out += kv([(ctx.L(names[k]), ctx.m(v)) for k, v in vals], " : ", align=True)
    if ctx.chance(0.6):
        out += ["", ctx.L("5. E-Way Bill Details"),
                f"{ctx.L('EWB No.')} : {t['eway']}   {ctx.L('EWB Date')} : {ctx.d(t['ack_date'])}   "
                f"{ctx.L('Valid Till')} : {ctx.d(t['due_date'])}"]
    out += ["", ctx.pick(["Generated by: e-Invoice System", "Digitally signed by NIC-IRP", "Signed QR Code attached"])]
    return "\n".join(out)


# =========================================================================================================
# 7. list_format (key_value)
# =========================================================================================================
def r_list(inv: dict, ctx: Ctx) -> str:
    sep = ctx.pick([": ", " - ", " : ", ":  "])
    head = [(ctx.lab("Invoice Number", "Invoice No", "Bill No", "Inv No"), inv["number"])]
    if inv["date_printed"]:
        head.append((ctx.lab("Invoice Date", "Date", "Bill Date"), ctx.d(inv["date"])))
    head.append((ctx.lab("Seller", "Supplier", "From", "Seller Name"), inv["seller_name"]))
    head.append((ctx.lab("Seller GSTIN", "Supplier GSTIN", "GSTIN (Seller)"), inv["seller_gstin"]))
    if ctx.chance(0.5):
        head.append((ctx.lab("Seller Address", "Address"), ", ".join(inv["seller"].address_lines)))
    if inv["buyer_printed"] and inv["buyer"] is not None:
        head.append((ctx.lab("Buyer", "Customer", "Bill To", "Buyer Name"), inv["buyer_name"]))
        if inv["buyer_gstin"]:
            head.append((ctx.lab("Buyer GSTIN", "Customer GSTIN", "GSTIN (Buyer)"), inv["buyer_gstin"]))
    if inv["pos_printed"]:
        head.append((ctx.lab("Place of Supply", "POS", "Supply State"), ctx.state_text(inv["pos"])))
    if ctx.chance(0.4):
        head.append((ctx.lab("Due Date", "Payment Due"), ctx.d(inv["traps"]["due_date"])))
    first, rest = head[:2], head[2:]
    if ctx.chance(0.5):
        ctx.rng.shuffle(rest)
    out = kv(first + rest, sep)
    out += ["", ctx.lab("Items", "Line Items", "Particulars", "Item Details") + ":"]
    form = ctx.pick(["a", "b", "c"])
    numbering = ctx.pick(["{}.", "{})", "-", "({})"])
    for i, it in enumerate(inv["items"]):
        n = numbering.format(i + 1)
        hsn = it["hsn"] if inv["hsn_printed"] else None
        disc = f" less {fmt_pct(it['disc_pct'])} disc" if it["disc_pct"] else ""
        if form == "a":
            s = f"{n} {it['description']}" + (f" (HSN {hsn})" if hsn else "") + \
                f" - {ctx.q(it['qty'])} {it['unit']} x {ctx.mc(it['rate'])}{disc} = {ctx.mc(it['amount'])} [GST {ctx.pct(it['gst_rate'])}]"
        elif form == "b":
            parts = [f"{ctx.L('Qty')}: {ctx.q(it['qty'])} {it['unit']}".rstrip(), f"{ctx.L('Rate')}: {ctx.m(it['rate'])}"]
            if it["disc_pct"]:
                parts.append(f"{ctx.L('Disc')}: {fmt_pct(it['disc_pct'])}")
            parts += [f"{ctx.lab('Taxable', 'Amount', 'Value')}: {ctx.m(it['amount'])}", f"{ctx.L('GST')}: {ctx.pct(it['gst_rate'])}"]
            if hsn:
                parts.insert(0, f"{ctx.L('HSN')}: {hsn}")
            s = f"{n} {it['description']} | " + " | ".join(parts)
        else:
            s = f"{n} {it['description']}" + (f", HSN {hsn}" if hsn else "") + \
                f", {ctx.q(it['qty'])} @ {ctx.m(it['rate'])}{disc}, taxable {ctx.m(it['amount'])}, GST {ctx.pct(it['gst_rate'])}"
        out.append(s)
    out.append("")
    out += kv(summary_rows(ctx), sep)
    return "\n".join(out)


# =========================================================================================================
# 8. csv_export (key_value, held out)
# =========================================================================================================
def r_csv(inv: dict, ctx: Ctx) -> str:
    delim = ctx.pick([",", ";", "\t", "|"])
    buf = io.StringIO()
    w = csv.writer(buf, delimiter=delim, lineterminator="\n")
    plain = lambda x: fmt_number(x, "none")  # noqa: E731
    head = [("Invoice No", inv["number"])]
    if inv["date_printed"]:
        head.append(("Invoice Date", ctx.d(inv["date"])))
    head += [("Seller Name", inv["seller_name"]), ("Seller GSTIN", inv["seller_gstin"])]
    if inv["buyer_printed"] and inv["buyer"] is not None:
        head.append(("Buyer Name", inv["buyer_name"]))
        head.append(("Buyer GSTIN", inv["buyer_gstin"] or ""))
    if inv["pos_printed"]:
        head.append(("Place of Supply", ctx.state_text(inv["pos"])))
    if ctx.chance(0.5):
        w.writerow([ctx.L(h) for h, _ in head])
        w.writerow([v for _, v in head])
    else:
        for h, v in head:
            w.writerow([ctx.L(h), v])
    w.writerow([])
    cols = ["Line", "Item", "HSN", "Qty", "Unit", "Rate", "Disc%", "Taxable", "GST%", "Line Total"]
    if not inv["hsn_printed"]:
        cols.remove("HSN")
    if not any(it["disc_pct"] for it in inv["items"]):
        cols.remove("Disc%")
    w.writerow([ctx.L(c) for c in cols])
    for i, it in enumerate(inv["items"]):
        c, s, g = line_tax(inv, it)
        vals = {"Line": str(i + 1), "Item": it["description"], "HSN": it["hsn"] or "", "Qty": fmt_qty(it["qty"]),
                "Unit": it["unit"], "Rate": plain(it["rate"]), "Disc%": fmt_pct(it["disc_pct"], "bare") if it["disc_pct"] else "0",
                "Taxable": plain(it["amount"]), "GST%": fmt_pct(it["gst_rate"], "bare"),
                "Line Total": plain(it["amount"] + c + s + g)}
        w.writerow([vals[c_] for c_ in cols])
    w.writerow([])
    tots = [("Taxable Value", inv["taxable"]), ("CGST", inv["cgst"]), ("SGST", inv["sgst"]), ("IGST", inv["igst"]),
            ("Round Off", inv["round_off"]), ("Invoice Total", inv["total"])]
    if ctx.chance(0.5):
        w.writerow([ctx.L(h) for h, _ in tots])
        w.writerow([plain(v) for _, v in tots])
    else:
        for h, v in tots:
            w.writerow([ctx.L(h), plain(v)])
    return buf.getvalue().rstrip("\n")


# =========================================================================================================
# 9. email_message (message)
# =========================================================================================================
def r_email(inv: dict, ctx: Ctx) -> str:
    s = inv["seller"]
    has_date = inv["date_printed"]
    dtxt = ctx.d(inv["date"]) if has_date else None
    subj = f"Invoice {inv['number']}" + (f" dated {dtxt}" if has_date else "") + f" - {inv['seller_name']}"
    out = [f"Subject: {subj}" if ctx.chance(0.7) else f"Re: {ctx.pick(['Invoice', 'Bill', 'Tax invoice'])} for your order"]
    greet_name = (inv["buyer"].contact or "Sir") if inv["buyer"] is not None else "Sir/Madam"
    out += ["", ctx.pick([f"Dear {greet_name},", "Dear Sir/Madam,", f"Hi {greet_name.split()[0]},", "Hello,"]), ""]
    po = inv["traps"]["po"]
    sent = f"Please find below the details of our invoice no. {inv['number']}"
    if has_date:
        sent += f" dated {dtxt}"
    if ctx.chance(0.4):
        sent += f" against your PO {po} dated {ctx.d(inv['traps']['po_date'])}"
    out.append(sent + ".")
    out.append("")
    if inv["buyer_printed"] and inv["buyer"] is not None:
        b = f"{ctx.lab('Bill to', 'Billed to', 'Customer')}: {inv['buyer_name']}"
        if inv["buyer_gstin"]:
            b += f" (GSTIN {inv['buyer_gstin']})"
        out.append(b)
    if inv["pos_printed"]:
        out.append(f"{ctx.lab('Place of supply', 'POS')}: {ctx.state_text(inv['pos'])}")
    out.append(ctx.pick(["Items:", "Details:", "Material supplied:", "Particulars:"]))
    for it in inv["items"]:
        hsn = f", HSN {it['hsn']}" if inv["hsn_printed"] else ""
        disc = f" less {fmt_pct(it['disc_pct'])} discount" if it["disc_pct"] else ""
        out.append(f"- {it['description']}{hsn}: {ctx.q(it['qty'])} {it['unit']} @ Rs {ctx.m(it['rate'])}{disc} = "
                   f"Rs {ctx.m(it['amount'])} (GST {ctx.pct(it['gst_rate'])})")
    out.append("")
    if ctx.chance(0.5):
        out += kv([(l, f"Rs {v}" if not v.startswith(("Rs", "₹", "INR")) else v) for l, v in summary_rows(ctx)])
    else:
        tax = "; ".join(f"{l} Rs {ctx.m(v)}" for l, v in tax_rows(ctx, show_zero=0.0))
        ro = f", round off {ctx.signed(inv['round_off'])}" if inv["round_off"] else ""
        out.append(f"The taxable value comes to Rs {ctx.m(inv['taxable'])}. Tax: {tax}{ro}. "
                   f"The total invoice value is Rs {ctx.m(inv['total'])}.")
    out.append("")
    if ctx.chance(0.5):
        t = inv["traps"]
        out.append(f"Kindly arrange the payment by {ctx.d(t['due_date'])} to our account {t['acno']} "
                   f"({t['bank']}, IFSC {t['ifsc']}).")
    out += ["", ctx.pick(["Regards,", "Thanks & Regards,", "Warm regards,"]), s.contact or "", inv["seller_name"],
            f"GSTIN: {inv['seller_gstin']}", s.phone]
    return "\n".join(out)


# =========================================================================================================
# 10. whatsapp_message (message)
# =========================================================================================================
def r_whatsapp(inv: dict, ctx: Ctx) -> str:
    import datetime as dt
    b = ctx.pick(["*", "", ""])
    msg_date = inv["date"] + dt.timedelta(days=ctx.pick([0, 0, 1, 2, 3]))
    sender = " ".join(inv["seller_name"].split()[:2])
    out = []
    if ctx.chance(0.6):
        out.append(f"[{inv['traps']['time']}, {fmt_date(msg_date, 'dd/mm/yyyy')}] {sender}: {ctx.pick(['Bill details 👇', 'Invoice', 'Sir pls find bill', 'Namaste 🙏'])}")
    out.append(f"{b}{ctx.lab('Bill No', 'Invoice No', 'Inv No', 'Bill')}:{b} {inv['number']}")
    if inv["date_printed"]:
        out.append(f"{b}{ctx.lab('Date', 'Dt', 'Bill Date')}:{b} {ctx.d(inv['date'])}")
    out.append(f"{b}{ctx.lab('From', 'Seller', 'Firm')}:{b} {inv['seller_name']}")
    out.append(f"{ctx.lab('GSTIN', 'GST', 'GST No')} {inv['seller_gstin']}")
    if inv["buyer_printed"] and inv["buyer"] is not None:
        line = f"{b}{ctx.lab('To', 'Party', 'Customer')}:{b} {inv['buyer_name']}"
        if inv["buyer_gstin"]:
            line += f" ({ctx.pick(['GSTIN', 'GST'])} {inv['buyer_gstin']})"
        out.append(line)
    if inv["pos_printed"]:
        out.append(f"{ctx.lab('POS', 'Place of supply')}: {ctx.state_text(inv['pos'])}")
    out.append("")
    for i, it in enumerate(inv["items"]):
        hsn = f" [{it['hsn']}]" if inv["hsn_printed"] else ""
        q = ctx.q(it["qty"])
        unit = it["unit"].lower() if it["unit"] else ""
        rate = fmt_number(it["rate"], ctx.grouping, drop_zero_paise=True)
        amt = fmt_number(it["amount"], ctx.grouping, drop_zero_paise=True)
        disc = f" -{fmt_pct(it['disc_pct'])}" if it["disc_pct"] else ""
        out.append(f"{i + 1}) {it['description']}{hsn} - {q} {unit} @ {rate}{disc} = {amt} ({ctx.pct(it['gst_rate'])})")
    out.append("")
    for l, v in summary_rows(ctx, currency_total=False):
        out.append(f"{l}: {v}")
    if ctx.chance(0.5):
        out[-1] = f"{b}{out[-1]}{b} " + ctx.pick(["🙏", "✅", "", "👍"])
    out.append(ctx.pick(["Pls send payment on GPay/UPI", "Payment by NEFT pls", "Thank you 🙏", "Kindly confirm receipt"]))
    return "\n".join(out)


# =========================================================================================================
# 11. thermal_receipt (receipt)
# =========================================================================================================
def r_thermal(inv: dict, ctx: Ctx) -> str:
    W = ctx.pick([32, 40, 42, 48])
    s = inv["seller"]
    out = [center(inv["seller_name"], W)]
    for a in s.address_lines:
        out.append(center(a, W))
    out.append(center(f"{ctx.lab('GSTIN', 'GST No', 'GSTIN No')}: {inv['seller_gstin']}", W))
    if ctx.chance(0.5):
        out.append(center(f"{ctx.L('Ph')}: {s.phone}", W))
    out.append(center(ctx.L(ctx.pick(["TAX INVOICE", "RETAIL INVOICE", "CASH MEMO / TAX INVOICE"])), W))
    out.append("-" * W)
    out.append(f"{ctx.lab('Bill No', 'Bill', 'Inv No', 'Receipt No')}: {inv['number']}")
    if inv["date_printed"]:
        out.append(f"{ctx.lab('Date', 'Dt')}: {ctx.d(inv['date'])} {inv['traps']['time'] if ctx.chance(0.7) else ''}".rstrip())
    if ctx.chance(0.5):
        out.append(f"{ctx.lab('Cashier', 'User', 'Counter')}: {ctx.pick(['01', '02', 'C1', 'ADMIN', 'POS-3'])}")
    if inv["buyer_printed"] and inv["buyer"] is not None:
        out.append(f"{ctx.lab('Customer', 'Name', 'Cust')}: {inv['buyer_name']}")
        if ctx.chance(0.5):
            out.append(f"{ctx.lab('Mobile', 'Ph')}: {inv['buyer'].phone}")
    if inv["buyer_gstin"]:
        out.append(f"{ctx.lab('Cust GSTIN', 'Buyer GSTIN', 'Customer GSTIN')}: {inv['buyer_gstin']}")
    if inv["pos_printed"]:
        out.append(f"{ctx.lab('Place of Supply', 'POS')}: {ctx.state_text(inv['pos'])}")
    out.append("-" * W)
    show_hsn = inv["hsn_printed"]
    qs = [ctx.q(it["qty"]) for it in inv["items"]]
    rs = [ctx.m(it["rate"]) for it in inv["items"]]
    as_ = [ctx.m(it["amount"]) for it in inv["items"]]
    qw, rw, aw = max(map(len, qs + ["Qty"])), max(map(len, rs + ["Rate"])), max(map(len, as_ + ["Amt"]))
    dw = W - (qw + rw + aw + 3)
    two_line = ctx.chance(0.6) or dw < 12
    if two_line:
        out.append(ctx.L("Item"))
        out.append((f"{ctx.L('HSN')}  " if show_hsn else "") + f"{ctx.L('Qty')} x {ctx.L('Rate')}".ljust(W - 10)
                   + ctx.L("Amount").rjust(10))
    else:
        out.append(f"{ctx.L('Item'):<{dw}} {ctx.L('Qty'):>{qw}} {ctx.L('Rate'):>{rw}} {ctx.L('Amt'):>{aw}}")
    out.append("-" * W)
    for it in inv["items"]:
        disc = f" -{fmt_pct(it['disc_pct'])}" if it["disc_pct"] else ""
        if two_line:
            # HSN goes on the quantity line: truncated descriptions can end in "(", so "(0405)" right after
            # the description would be ambiguous
            out.append(it["description"] + (f"  GST {ctx.pct(it['gst_rate'])}" if len(inv['groups']) > 1 else ""))
            left = f"  {it['hsn'] + '  ' if show_hsn else ''}{ctx.q(it['qty'])} x {ctx.m(it['rate'])}{disc}"
            out.append(left.ljust(W - 12) + ctx.m(it["amount"]).rjust(12))
        else:
            desc = it["description"]
            if len(desc) > dw:
                out.append(desc)
                desc = ""
            out.append(f"{desc:<{dw}} {ctx.q(it['qty']):>{qw}} {ctx.m(it['rate']):>{rw}} {ctx.m(it['amount']):>{aw}}")
            extra = []
            if show_hsn:
                extra.append(f"HSN {it['hsn']}")
            if it["disc_pct"]:
                extra.append(f"disc {fmt_pct(it['disc_pct'])}")
            if len(inv["groups"]) > 1:
                extra.append(f"GST {ctx.pct(it['gst_rate'])}")
            if extra:
                out.append("  " + ", ".join(extra))
    out.append("-" * W)
    n_items = len(inv["items"])
    tq = sum(it["qty"] for it in inv["items"])
    if ctx.chance(0.6):
        out.append(f"{ctx.L('Items')}: {n_items}  {ctx.lab('Qty', 'Total Qty')}: {ctx.q(tq)}")
    for l, v in summary_rows(ctx, tax_totals=True):
        out.append(receipt_row(l, v, W))
    out.append("-" * W)
    if ctx.chance(0.5):
        tender = float((int(inv["total"] / 100) + 1) * 100) if inv["total"] > 0 else 0.0
        mode = ctx.pick(["CASH", "Cash", "UPI", "CARD"])
        if mode.upper() == "CASH":
            out.append(f"{ctx.L('Cash Tendered')}: {ctx.m(tender)}")
            out.append(f"{ctx.L('Change')}: {ctx.m(tender - inv['total'])}")
        else:
            out.append(f"{ctx.lab('Paid by', 'Payment Mode')}: {mode} {ctx.m(inv['total'])}")
    if ctx.chance(0.6):
        out.append(center(ctx.pick(["Thank You! Visit Again", "*** THANK YOU ***", "Goods once sold will not be taken back"]), W))
    return "\n".join(out)


# =========================================================================================================
# 12. restaurant_bill (receipt)
# =========================================================================================================
def r_restaurant(inv: dict, ctx: Ctx) -> str:
    W = ctx.pick([36, 40, 42])
    t = inv["traps"]
    out = [center(inv["seller_name"], W)] + [center(a, W) for a in inv["seller"].address_lines]
    out.append(center(f"{ctx.lab('GSTIN', 'GST No')}: {inv['seller_gstin']}", W))
    if ctx.chance(0.6):
        out.append(center(f"{ctx.lab('FSSAI No', 'FSSAI Lic No')}: {t['fssai']}", W))
    out.append(center(ctx.L(ctx.pick(["TAX INVOICE", "BILL", "Tax Invoice"])), W))
    out.append("=" * W)
    out.append(f"{ctx.lab('Bill No', 'Bill #', 'Invoice No')}: {inv['number']}")
    if inv["date_printed"]:
        out.append(f"{ctx.lab('Date', 'Dt')}: {ctx.d(inv['date'])}" + (f"  {ctx.L('Time')}: {t['time']}" if ctx.chance(0.6) else ""))
    if ctx.chance(0.7):
        out.append(f"{ctx.lab('Table', 'Table No', 'Tbl')}: {ctx.rng.randint(1, 40)}   {ctx.lab('Covers', 'Pax')}: {ctx.rng.randint(1, 8)}")
    if ctx.chance(0.5):
        out.append(f"{ctx.lab('Steward', 'Waiter', 'Captain')}: {t['salesman'].split()[0]}   {ctx.L('KOT')}: {t['kot']}")
    if inv["buyer_printed"] and inv["buyer"] is not None:
        out.append(f"{ctx.lab('Guest', 'Customer', 'Name')}: {inv['buyer_name']}")
    if inv["pos_printed"]:
        out.append(f"{ctx.lab('Place of Supply', 'POS')}: {ctx.state_text(inv['pos'])}")
    out.append("-" * W)
    iw = W - 22
    out.append(f"{ctx.L('Item'):<{iw}}{ctx.L('Qty'):>4}{ctx.L('Rate'):>8}{ctx.L('Amount'):>10}")
    out.append("-" * W)
    for it in inv["items"]:
        d = it["description"]
        if len(d) > iw - 1:
            out.append(d)
            d = ""
        out.append(f"{d:<{iw}}{ctx.q(it['qty']):>4}{ctx.m(it['rate']):>8}{ctx.m(it['amount']):>10}")
    out.append("-" * W)
    for l, v in summary_rows(ctx, tax_totals=True):
        out.append(receipt_row(l, v, W))
    out.append("=" * W)
    if ctx.chance(0.4):
        out.append(f"{ctx.L('Paid via')}: {ctx.pick(['UPI', 'Card', 'Cash'])}")
    out.append(center(ctx.pick(["Thank you! Visit again", "Have a nice day!", "Thank You"]), W))
    return "\n".join(out)


# =========================================================================================================
# 13. ocr_scrambled (ocr): pdftotext without -layout; table cells often come out column by column
# =========================================================================================================
def r_ocr(inv: dict, ctx: Ctx) -> str:
    out = []
    if ctx.chance(0.5):
        out.append(ctx.pick(["Page 1 of 1", "Original for Recipient", "ORIGINAL", "Duplicate for Transporter"]))
    title = ctx.L(ctx.pick(["TAX INVOICE", "Tax Invoice", "INVOICE"]))
    seller = seller_lines(ctx)
    meta = [number_line(ctx)]
    dl = date_line(ctx)
    if dl:
        meta.append(dl)
    meta += trap_lines(ctx, ["po", "challan", "eway", "vehicle"], p=0.35)
    p = pos_line(ctx)
    if p:
        meta.append(p)
    # labels and values split onto separate lines, sometimes all labels first
    pairs = [m.split(": ", 1) for m in meta]
    mode = ctx.pick(["split", "column", "inline"])
    if mode == "split":
        meta_lines = [x for a, b in pairs for x in (a.strip(), b.strip())]
    elif mode == "column":
        meta_lines = [a.strip() for a, _ in pairs] + [b.strip() for _, b in pairs]
    else:
        meta_lines = [f"{a.strip()}   {b.strip()}" for a, b in pairs]
    blocks = [[title], seller, meta_lines]
    bb = buyer_block(ctx)
    if bb:
        blocks.append(bb)
    sb = ship_block(ctx)
    if sb:
        blocks.append(sb)
    order = [0, 1, 2] + list(range(3, len(blocks)))
    if ctx.chance(0.4):
        order = [1, 0] + order[2:]
    for i in order:
        out += blocks[i] + [""]
    keys = ["sl", "desc", "hsn", "qty", "rate", "disc_pct", "amount"]
    if len(inv["groups"]) > 1 or ctx.chance(0.4):
        keys.insert(-1, "gst_pct")
    keys = [k for k in keys if not (k == "hsn" and not inv["hsn_printed"])]
    if not any(it["disc_pct"] for it in inv["items"]):
        keys.remove("disc_pct")
    hdrs = [ctx.L(ctx.pick(COLS[k][0])) for k in keys]
    rows = [[cell(ctx, k, i, it) for k in keys] for i, it in enumerate(inv["items"])]
    tmode = ctx.pick(["column", "row_cells", "row"]) if len(rows) <= 15 else ctx.pick(["row_cells", "row"])
    if tmode == "column":
        for j, h in enumerate(hdrs):
            out.append(h)
            out += [r[j] for r in rows]
    elif tmode == "row_cells":
        out += hdrs
        for r in rows:
            out += r
    else:
        out.append(" ".join(hdrs))
        out += ["  ".join(r) for r in rows]
    out.append("")
    srows = summary_rows(ctx, tax_totals=True)
    if ctx.chance(0.5):
        out += [l for l, _ in srows] + [v for _, v in srows]
    else:
        out += [f"{l} {v}" for l, v in srows]
    if ctx.chance(0.5):
        out += ["", ctx.words(inv["total"])]
    out += bank_lines(ctx, 0.4)
    out += ["", f"For {inv['seller_name']}", "Authorised Signatory"]
    # random merges of short adjacent lines
    merged = []
    for line in out:
        if merged and line and merged[-1] and len(line) < 25 and len(merged[-1]) < 25 and ctx.chance(0.12):
            merged[-1] = merged[-1] + "  " + line
        else:
            merged.append(line)
    return "\n".join(merged)


RENDERERS = {
    "tally_classic": r_tally,
    "modern_table": r_modern,
    "service_invoice": r_service,
    "distributor": r_distributor,
    "two_column": r_two_column,
    "einvoice_kv": r_einvoice,
    "list_format": r_list,
    "csv_export": r_csv,
    "email_message": r_email,
    "whatsapp_message": r_whatsapp,
    "thermal_receipt": r_thermal,
    "restaurant_bill": r_restaurant,
    "ocr_scrambled": r_ocr,
}


def render(inv: dict, rng: random.Random) -> str:
    ctx = Ctx(inv, rng)
    text = RENDERERS[inv["layout"]](inv, ctx)
    ws = 0.0
    if inv["layout"] == "ocr_scrambled":
        ws = rng.uniform(0.05, 0.2)
    elif inv.get("label_noise", 0) > 0:
        ws = rng.uniform(0.0, 0.08)
    if ws:
        text = whitespace_noise(text, rng, ws)
    # collapse 3+ blank lines
    lines = text.split("\n")
    out, blank = [], 0
    for line in lines:
        blank = blank + 1 if not line.strip() else 0
        if blank <= 1:
            out.append(line.rstrip())
    return "\n".join(out).strip("\n")
