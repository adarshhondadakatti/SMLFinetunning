"""Unit tests for the model-free parts. Run: python -m unittest discover -s tests -v"""
from __future__ import annotations

import datetime as dt
import json
import random
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gst.formatting import DATE_FORMATS, fmt_date, fmt_number, int_to_words_indian  # noqa: E402
from gst.generator import HELD_OUT_LAYOUTS, LAYOUTS, make_example, sample_invoice  # noqa: E402
from gst.gstin import checksum_char, is_valid_gstin, make_gstin  # noqa: E402
from gst.metrics import aggregate, score_example  # noqa: E402
from gst.parsing import normalise, parse_and_normalise, parse_date, parse_output  # noqa: E402
from gst.pools import EntityPools, all_pool_strings  # noqa: E402
from gst.schema import FIELDS, ITEM_FIELDS, build_prompt, to_json  # noqa: E402
from gst.states import STATES, canonical_state  # noqa: E402
from gst.validate import auto_approved, check_invoice  # noqa: E402


def _examples(n_per_layout=40, split="train", ocr=False):
    pools = EntityPools(split)
    out = []
    for li, layout in enumerate(LAYOUTS):
        rng = random.Random(1000 + li)
        for _ in range(n_per_layout):
            out.append(make_example(rng, pools, layout, ocr_values=ocr))
    return out


def _squash(s: str) -> str:
    return " ".join(s.split())


class TestGSTIN(unittest.TestCase):
    def test_known_valid(self):
        self.assertTrue(is_valid_gstin("27AAPFU0939F1ZV"))
        self.assertFalse(is_valid_gstin("27AAPFU0939F1ZX"))
        self.assertFalse(is_valid_gstin("99AAPFU0939F1ZV"))  # unknown state code
        self.assertFalse(is_valid_gstin(None))

    def test_generated_are_valid(self):
        rng = random.Random(0)
        for code in STATES:
            for _ in range(20):
                g = make_gstin(rng, code)
                self.assertTrue(is_valid_gstin(g), g)
                self.assertEqual(g[14], checksum_char(g[:14]))


class TestStatesAndFormats(unittest.TestCase):
    def test_canonical_state(self):
        for s in ["Maharashtra", "MAHARASHTRA", "27-Maharashtra", "Maharashtra (27)", "27 - MAHARASHTRA", "MH",
                  "27", "Maharashtra, Code: 27"]:
            self.assertEqual(canonical_state(s), "Maharashtra", s)
        self.assertEqual(canonical_state("Orissa"), "Odisha")
        self.assertEqual(canonical_state("J&K"), "Jammu and Kashmir")
        self.assertIsNone(canonical_state("Atlantis"))

    def test_dates_roundtrip_day_first(self):
        d = dt.date(2025, 4, 3)
        for f in DATE_FORMATS:
            self.assertEqual(parse_date(fmt_date(d, f)), "2025-04-03", f)

    def test_indian_grouping(self):
        self.assertEqual(fmt_number(123456.0), "1,23,456.00")
        self.assertEqual(fmt_number(12345678.9), "1,23,45,678.90")
        self.assertEqual(fmt_number(999.5, "none"), "999.50")
        self.assertEqual(int_to_words_indian(123456), "One Lakh Twenty Three Thousand Four Hundred Fifty Six")


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.examples = _examples(40)

    def test_targets_follow_schema(self):
        for ex in self.examples:
            t = ex["target"]
            self.assertEqual(list(t), FIELDS)
            for it in t["line_items"]:
                self.assertEqual(list(it), ITEM_FIELDS)
            self.assertTrue(is_valid_gstin(t["seller_gstin"]))
            if t["buyer_gstin"] is not None:
                self.assertTrue(is_valid_gstin(t["buyer_gstin"]))
            json.loads(to_json(t))

    def test_ground_truth_passes_business_rules(self):
        for ex in self.examples:
            checks = check_invoice(ex["target"], ex["text"])
            fails = [c for c in checks if c.status == "fail"
                     and not (c.name == "required_fields" and ex["target"]["invoice_date"] is None)]
            self.assertEqual(fails, [], (ex["layout"], fails))

    def test_string_values_are_printed(self):
        for ex in self.examples:
            t, text = ex["target"], _squash(ex["text"])
            for f in ("invoice_number", "seller_gstin", "buyer_gstin"):
                if t[f] is not None:
                    self.assertIn(t[f], text, (ex["layout"], f))
            if ex["label_noise"] == 0:
                self.assertIn(_squash(t["seller_name"]), text, ex["layout"])
                if t["buyer_name"]:
                    self.assertIn(_squash(t["buyer_name"]), text, ex["layout"])
                for it in t["line_items"]:
                    self.assertIn(_squash(it["description"]), text, ex["layout"])
                    if it["hsn"]:
                        self.assertIn(it["hsn"], text)

    def test_money_values_are_printed(self):
        for ex in self.examples:
            t, text = ex["target"], ex["text"]
            for f in ("taxable_value", "total_amount"):
                forms = {fmt_number(t[f], g) for g in ("indian", "western", "none")}
                self.assertTrue(any(x in text for x in forms), (ex["layout"], f, t[f]))
            for f in ("cgst", "sgst", "igst"):
                if t[f]:
                    forms = {fmt_number(t[f], g) for g in ("indian", "western", "none")}
                    self.assertTrue(any(x in text for x in forms), (ex["layout"], f, t[f]))

    def test_absent_fields_not_printed(self):
        # "Counter: POS-3" (point-of-sale terminal) is a deliberate trap, not a place of supply
        pos_label = re.compile(r"place\s*of\s*supply|\bPOS\b(?!-\d)|supply\s*state|state\s*of\s*supply", re.I)
        for ex in self.examples:
            if ex["target"]["place_of_supply"] is None and ex["label_noise"] == 0:
                self.assertIsNone(pos_label.search(ex["text"]), ex["layout"])
            if all(it["hsn"] is None for it in ex["target"]["line_items"]) and ex["label_noise"] == 0:
                self.assertNotRegex(ex["text"], r"\bHSN\b|\bSAC\b", ex["layout"])

    def test_every_layout_and_null_rate(self):
        layouts = {ex["layout"] for ex in self.examples}
        self.assertEqual(layouts, set(LAYOUTS))
        absent = sum(bool(ex["absent"]) for ex in self.examples) / len(self.examples)
        self.assertTrue(0.08 < absent < 0.2, absent)

    def test_long_invoices_exist(self):
        pools = EntityPools("train")
        rng = random.Random(5)
        ns = [len(sample_invoice(rng, pools, "tally_classic")["items"]) for _ in range(800)]
        self.assertTrue(any(20 <= n <= 40 for n in ns))
        self.assertLessEqual(max(ns), 40)

    def test_train_test_pools_disjoint(self):
        self.assertEqual(all_pool_strings("train") & all_pool_strings("test"), set())

    def test_held_out_layouts(self):
        self.assertEqual(len(HELD_OUT_LAYOUTS), 2)
        self.assertGreaterEqual(len(LAYOUTS) - len(HELD_OUT_LAYOUTS), 10)

    def test_gst2_rates(self):
        from gst.catalog import CATALOG, GST2_DATE
        cement = next(i for i in CATALOG["hardware"] if i.name == "Cement")
        self.assertEqual(cement.rate_on(GST2_DATE - dt.timedelta(days=1), 400), 28)
        self.assertEqual(cement.rate_on(GST2_DATE, 400), 18)
        shirt = next(i for i in CATALOG["textiles"] if i.name == "Men's Cotton Shirt")
        self.assertEqual(shirt.rate_on(GST2_DATE, 1800), 5)
        self.assertEqual(shirt.rate_on(GST2_DATE - dt.timedelta(days=1), 1800), 12)


class TestParsing(unittest.TestCase):
    def setUp(self):
        self.gold = make_example(random.Random(3), EntityPools("test"), "modern_table")["target"]
        self.js = to_json(self.gold)

    def test_plain_and_fenced(self):
        for raw in [self.js, f"```json\n{self.js}\n```", f"Sure! Here is the JSON:\n{self.js}\nHope this helps."]:
            pred, info = parse_and_normalise(raw)
            self.assertTrue(score_example(pred, self.gold)["all_correct"], raw[:60])

    def test_truncated_is_repaired(self):
        for cut in (0.5, 0.8, 0.95):
            obj, info = parse_output(self.js[: int(len(self.js) * cut)])
            self.assertIsNotNone(obj, cut)

    def test_lenient_values(self):
        raw = ('{"invoice_number":"A/1","invoice_date":"03/04/2025","seller_name":"X","seller_gstin":"27aapfu0939f1zv",'
               '"buyer_name":null,"buyer_gstin":"","place_of_supply":"27-Maharashtra","line_items":[{"description":"a",'
               '"hsn":"0902","quantity":"2","rate":"₹1,250.00","gst_rate":"18%","amount":"2,500.00"}],'
               '"taxable_value":"Rs. 2,500.00","cgst":"225","sgst":225,"igst":0,"total_amount":"2,950"}')
        p = normalise(json.loads(raw))
        self.assertEqual(p["invoice_date"], "2025-04-03")
        self.assertEqual(p["seller_gstin"], "27AAPFU0939F1ZV")
        self.assertIsNone(p["buyer_gstin"])
        self.assertEqual(p["line_items"][0]["rate"], 1250.0)
        self.assertEqual(p["line_items"][0]["gst_rate"], 18.0)
        self.assertEqual(p["total_amount"], 2950.0)
        self.assertTrue(auto_approved(check_invoice(p)))

    def test_ocr_digits_in_numbers(self):
        raw = '{"invoice_number":"A1","igst":448S5.45,"total_amount":1874G.0,"line_items":[{"quantity":Z,"rate":390.0}]}'
        pred, info = parse_and_normalise(raw)
        self.assertIsNotNone(pred)
        self.assertIsNone(pred["igst"])            # corrupted value counts as missing, not as 448
        self.assertIsNone(pred["total_amount"])
        self.assertIsNone(pred["line_items"][0]["quantity"])
        self.assertEqual(pred["line_items"][0]["rate"], 390.0)
        self.assertEqual(pred["invoice_number"], "A1")

    def test_garbage(self):
        pred, info = parse_and_normalise("I cannot help with that.")
        self.assertIsNone(pred)

    def test_grounding_catches_copied_values(self):
        ex = make_example(random.Random(21), EntityPools("test"), "modern_table")
        other = make_example(random.Random(22), EntityPools("test"), "modern_table")
        ok = {c.name: c.status for c in check_invoice(ex["target"], ex["text"])}
        self.assertEqual(ok["values_in_text"], "pass")
        copied = {c.name: c.status for c in check_invoice(other["target"], ex["text"])}
        self.assertEqual(copied["values_in_text"], "fail")
        self.assertEqual(copied["total_sum"], "pass")  # internally consistent, so arithmetic cannot catch it
        self.assertEqual({c.name: c.status for c in check_invoice(ex["target"])}["values_in_text"], "skip")


class TestMetrics(unittest.TestCase):
    def test_perfect_and_errors(self):
        gold = make_example(random.Random(11), EntityPools("test"), "tally_classic")["target"]
        s = score_example(json.loads(json.dumps(gold)), gold)
        self.assertTrue(s["all_correct"])
        bad = json.loads(json.dumps(gold))
        bad["seller_name"] = bad["seller_name"].upper().replace(".", "") + "  "
        self.assertTrue(score_example(normalise(bad), gold)["fields"]["seller_name"])
        bad["total_amount"] += 1
        bad["line_items"] = bad["line_items"][:-1] if len(bad["line_items"]) > 1 else []
        s2 = score_example(normalise(bad), gold)
        self.assertFalse(s2["fields"]["total_amount"])
        self.assertFalse(s2["fields"]["line_items"])
        self.assertFalse(s2["all_correct"])

    def test_false_fill(self):
        gold = make_example(random.Random(11), EntityPools("test"), "tally_classic")["target"]
        gold = dict(gold, place_of_supply=None)
        pred = dict(gold, place_of_supply="Goa")
        s = score_example(pred, gold)
        self.assertEqual(s["false_fill"], 1)
        agg = aggregate([{"score": s, "auto_approved": True}])
        self.assertGreater(agg["false_fill_rate"], 0)

    def test_prompt_contains_schema_and_text(self):
        p = build_prompt("INVOICE TEXT HERE")
        self.assertIn('"invoice_number"', p)
        self.assertIn("INVOICE TEXT HERE", p)
        self.assertIn("null", p)


if __name__ == "__main__":
    unittest.main()
