"""Generate the synthetic dataset (plan section 5).

    python build_dataset.py                       # default sizes into data/
    python build_dataset.py --tokenizer google/gemma-3-270m-it   # also report real token lengths

Writes data/{train,val,test,test_unseen,test_ocr}.jsonl, data/one_shot.json and data/stats.json.
Train/val use the train entity pools and the 11 training layouts. Test splits use the disjoint test pools;
test_unseen uses only the 2 held-out layout families; test_ocr also corrupts values (measured, never trained on).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
from collections import Counter

from gst.generator import HELD_OUT_LAYOUTS, TRAIN_LAYOUTS, make_example, sample_layout
from gst.pools import EntityPools
from gst.schema import to_json
from gst.validate import check_invoice


def build_split(name: str, n: int, seed: int, pools: EntityPools, layouts: list[str], ocr: bool = False) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        layout = sample_layout(rng, layouts)
        ex = make_example(rng, pools, layout, ocr_values=ocr)
        rows.append({"id": f"{name}-{i:05d}", "split": name, **ex})
    return rows


def one_shot_example(seed: int) -> dict:
    """A short, fixed worked example for the one-shot baseline (train pools, never a test invoice)."""
    rng = random.Random(seed)
    pools = EntityPools("train")
    while True:
        ex = make_example(rng, pools, "modern_table")
        if 2 <= ex["n_items"] <= 3 and len(ex["text"]) < 1600 and not ex["absent"] and ex["label_noise"] == 0:
            return {"text": ex["text"], "target": ex["target"]}


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None


def split_stats(rows: list[dict]) -> dict:
    chars = [len(r["text"]) + len(to_json(r["target"])) for r in rows]
    fails = Counter()
    for r in rows:
        for c in check_invoice(r["target"]):
            if c.status == "fail" and not (c.name == "required_fields" and r["target"]["invoice_date"] is None):
                fails[c.name] += 1
    return {
        "n": len(rows),
        "layouts": dict(Counter(r["layout"] for r in rows).most_common()),
        "styles": dict(Counter(r["style"] for r in rows).most_common()),
        "items": {"mean": round(statistics.mean(r["n_items"] for r in rows), 2),
                  "max": max(r["n_items"] for r in rows),
                  "20_plus": sum(r["n_items"] >= 20 for r in rows)},
        "absent_field_invoices": sum(bool(r["absent"]) for r in rows),
        "b2c": sum(r["b2c"] for r in rows),
        "inter_state": sum(not r["intra"] for r in rows),
        "multi_rate": sum(r["multi_rate"] for r in rows),
        "gst2_dated": sum(r["gst2"] for r in rows),
        "label_noise": sum(r["label_noise"] > 0 for r in rows),
        "chars_text_plus_target": {"p50": pct(chars, 0.5), "p95": pct(chars, 0.95), "max": max(chars)},
        "ground_truth_check_failures": dict(fails),
    }


def token_stats(rows: list[dict], tokenizer: str, max_len: int) -> dict:
    from transformers import AutoTokenizer

    from gst.schema import build_messages

    tok = AutoTokenizer.from_pretrained(tokenizer)
    prompts = [tok.apply_chat_template(build_messages(r["text"]), tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False) for r in rows]
    targets = [to_json(r["target"]) for r in rows]
    p = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    a = [len(x) + 1 for x in tok(targets, add_special_tokens=False)["input_ids"]]
    tot = [x + y for x, y in zip(p, a)]
    return {
        "prompt": {"p50": pct(p, 0.5), "p95": pct(p, 0.95), "max": max(p)},
        "answer": {"p50": pct(a, 0.5), "p95": pct(a, 0.95), "max": max(a)},
        "total": {"p50": pct(tot, 0.5), "p95": pct(tot, 0.95), "p99": pct(tot, 0.99), "max": max(tot),
                  "mean": round(statistics.mean(tot), 1)},
        f"over_max_len_{max_len}": sum(t > max_len for t in tot),
        "total_tokens": sum(tot),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=20261120)
    ap.add_argument("--train", type=int, default=8000)
    ap.add_argument("--val", type=int, default=300)
    ap.add_argument("--test", type=int, default=500)
    ap.add_argument("--test_unseen", type=int, default=200)
    ap.add_argument("--test_ocr", type=int, default=100)
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer to report token lengths with (optional)")
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--new_one_shot", action="store_true",
                    help="regenerate data/one_shot.json (changes the one-shot baseline's prompt)")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    train_pools, test_pools = EntityPools("train"), EntityPools("test")
    plan = [
        ("train", args.train, args.seed + 1, train_pools, TRAIN_LAYOUTS, False),
        ("val", args.val, args.seed + 2, train_pools, TRAIN_LAYOUTS, False),
        ("test", args.test, args.seed + 3, test_pools, TRAIN_LAYOUTS, False),
        ("test_unseen", args.test_unseen, args.seed + 4, test_pools, HELD_OUT_LAYOUTS, False),
        ("test_ocr", args.test_ocr, args.seed + 5, test_pools, TRAIN_LAYOUTS, True),
    ]
    stats = {"seed": args.seed, "held_out_layouts": HELD_OUT_LAYOUTS, "splits": {}}
    for name, n, seed, pools, layouts, ocr in plan:
        if n <= 0:
            continue
        rows = build_split(name, n, seed, pools, layouts, ocr)
        write_jsonl(os.path.join(args.out, f"{name}.jsonl"), rows)
        stats["splits"][name] = split_stats(rows)
        if args.tokenizer and name in ("train", "test", "test_unseen"):
            stats["splits"][name]["tokens"] = token_stats(rows, args.tokenizer, args.max_len)
        s = stats["splits"][name]
        print(f"{name:12s} n={n:5d}  mean items={s['items']['mean']:5.2f}  20+ items={s['items']['20_plus']:3d}  "
              f"absent={s['absent_field_invoices']:4d}  multi-rate={s['multi_rate']:4d}  "
              f"truth-check failures={sum(s['ground_truth_check_failures'].values())}")
        if "tokens" in s:
            t = s["tokens"]["total"]
            print(f"{'':12s} tokens p50={t['p50']} p95={t['p95']} max={t['max']}  "
                  f"over {args.max_len}: {s['tokens'][f'over_max_len_{args.max_len}']}")
    shot_path = os.path.join(args.out, "one_shot.json")
    if args.new_one_shot or not os.path.exists(shot_path):  # keep the baseline's worked example fixed
        with open(shot_path, "w", encoding="utf-8") as f:
            json.dump(one_shot_example(args.seed + 99), f, ensure_ascii=False, indent=1)
    with open(os.path.join(args.out, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1)
    print(f"wrote {args.out}/ (stats in {args.out}/stats.json)")


if __name__ == "__main__":
    main()
