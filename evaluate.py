"""Evaluate base-model baselines and the fine-tuned model on the same invoices (plan section 8).

    # quick check after the 200-step trial
    python evaluate.py --finetuned outputs/trial --splits test --limit 50
    # full evaluation (+ real invoices if data/test_real.jsonl exists)
    python evaluate.py --finetuned outputs/gemma3-270m-gst --cpu_bench 10
    # rebuild metrics and report from saved predictions, without running any model
    python evaluate.py --from_predictions

Systems
  base_zero_shot   base model, identical prompt (full schema + rules)
  base_one_shot    base model, same prompt plus one worked example (data/one_shot.json)
  finetuned        fine-tuned model, same zero-shot prompt it was trained on
  --extra NAME=PATH  any other model, zero-shot (e.g. the optional ~2B ceiling model)

Greedy decoding for all. Generation cap per invoice = 1.3 x gold-answer tokens + 64 (same for every system).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gc
import json
import math
import os
import random
import sys
from collections import Counter

from gst.metrics import aggregate, breakdown, item_bucket, score_example
from gst.parsing import parse_and_normalise
from gst.report import write_report
from gst.schema import to_json
from gst.validate import CHECK_LABELS, auto_approved, check_invoice, checks_to_dicts

SYSTEM_LABELS = {"base_zero_shot": "Base (zero-shot)", "base_one_shot": "Base (one-shot)", "finetuned": "Fine-tuned",
                 "gguf_bf16": "Fine-tuned, llama.cpp BF16 (CPU)", "gguf_q8_0": "Fine-tuned, llama.cpp Q8_0 (CPU)",
                 "gguf_q4_k_m": "Fine-tuned, llama.cpp Q4_K_M (CPU)"}


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="google/gemma-3-270m-it")
    ap.add_argument("--finetuned", default="outputs/gemma3-270m-gst")
    ap.add_argument("--systems", default="base_zero_shot,base_one_shot,finetuned")
    ap.add_argument("--extra", action="append", default=[], help="NAME=PATH, evaluated zero-shot")
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", default="test_real,test,test_unseen,test_ocr",
                    help="missing split files are skipped (test_real is optional until you label real invoices)")
    ap.add_argument("--limit", type=int, default=0, help="first N invoices per split (0 = all)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--cap_factor", type=float, default=1.3)
    ap.add_argument("--cap_extra", type=int, default=64)
    ap.add_argument("--cap_max", type=int, default=6144)
    ap.add_argument("--gpu_bench", type=int, default=20, help="invoices for batch-1 GPU latency (0 = skip)")
    ap.add_argument("--cpu_bench", type=int, default=0, help="invoices for batch-1 CPU latency (fine-tuned only)")
    ap.add_argument("--n_examples", type=int, default=6)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="results")
    ap.add_argument("--device", default=None)
    ap.add_argument("--from_predictions", action="store_true")
    return ap.parse_args()


def read_jsonl(path, limit=0):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_splits(args) -> dict[str, list[dict]]:
    out = {}
    for sp in [s.strip() for s in args.splits.split(",") if s.strip()]:
        p = os.path.join(args.data, f"{sp}.jsonl")
        if not os.path.exists(p):
            print(f"[skip] {p} not found", file=sys.stderr)
            continue
        out[sp] = read_jsonl(p, args.limit)
    return out


def system_specs(args) -> dict[str, tuple[str, bool]]:
    """name -> (model path, one_shot?)"""
    specs = {}
    for s in [x.strip() for x in args.systems.split(",") if x.strip()]:
        if s == "base_zero_shot":
            specs[s] = (args.base, False)
        elif s == "base_one_shot":
            specs[s] = (args.base, True)
        elif s == "finetuned":
            specs[s] = (args.finetuned, False)
        else:
            raise SystemExit(f"unknown system {s}")
    for e in args.extra:
        name, path = e.split("=", 1)
        specs[name] = (path, False)
        SYSTEM_LABELS.setdefault(name, name)
    return specs


def score_rows(rows: list[dict], preds: list[dict]) -> list[dict]:
    recs = []
    for r, p in zip(rows, preds):
        pred, info = parse_and_normalise(p["raw"])
        checks = check_invoice(pred, r["text"])
        score = score_example(pred, r["target"])
        recs.append({
            "id": r["id"], "style": r.get("style", "real"), "layout": r.get("layout", "real"),
            "seen_layout": r.get("seen_layout", True), "n_items": r.get("n_items", len(r["target"]["line_items"])),
            "raw": p["raw"], "n_tokens": p.get("n_tokens"), "hit_cap": p.get("hit_cap"), "parse": info,
            "pred": pred, "score": score, "checks": checks_to_dicts(checks), "auto_approved": auto_approved(checks),
            "latency": p.get("batch_seconds"),
        })
    return recs


def summarise(recs: list[dict]) -> dict:
    return {
        "overall": aggregate(recs),
        "by_style": breakdown(recs, lambda r: r["style"]),
        "by_layout": breakdown(recs, lambda r: f"{r['layout']}{'' if r['seen_layout'] else ' (unseen)'}"),
        "by_items": breakdown(recs, lambda r: item_bucket(r["n_items"])),
    }


def check_failure_rates(recs: list[dict]) -> dict:
    c = Counter()
    for r in recs:
        for ch in r["checks"]:
            if ch["status"] == "fail":
                c[ch["name"]] += 1
    return {k: round(100.0 * c[k] / len(recs), 2) for k in CHECK_LABELS} if recs else {}


def pick_examples(splits, all_recs, systems, n, seed) -> list[dict]:
    sp = "test" if "test" in splits else next(iter(splits), None)
    if sp is None or n <= 0:
        return []
    rng = random.Random(seed)
    idx = sorted(rng.sample(range(len(splits[sp])), min(n, len(splits[sp]))))
    out = []
    for i in idx:
        row = splits[sp][i]
        ex = {"split": sp, "id": row["id"], "layout": row.get("layout"), "text": row["text"], "gold": row["target"],
              "outputs": {}}
        for sy in systems:
            recs = all_recs.get(sp, {}).get(sy)
            if recs:
                r = recs[i]
                ex["outputs"][sy] = {"raw": r["raw"][:3000], "fields": r["score"]["fields"],
                                     "checks": r["checks"], "auto_approved": r["auto_approved"]}
        out.append(ex)
    return out


def run_models(args, splits) -> tuple[dict, dict]:
    import torch

    from gst.modeling import (chat_prompt, end_of_turn_text, generate, load_model, load_tokenizer,
                              measure_latency, pick_dtype)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    specs = system_specs(args)
    shot = None
    if any(one for _, one in specs.values()):
        # one_shot.json is a repo asset, not a split: --data may point elsewhere
        shot_path = os.path.join(args.data, "one_shot.json")
        if not os.path.exists(shot_path):
            shot_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "one_shot.json")
        with open(shot_path, encoding="utf-8") as f:
            shot = json.load(f)
    all_recs: dict[str, dict[str, list]] = {sp: {} for sp in splits}
    speed: dict[str, dict] = {}
    by_path: dict[str, list[str]] = {}
    for name, (path, _) in specs.items():
        by_path.setdefault(path, []).append(name)

    for path, names in by_path.items():
        print(f"\n=== loading {path} for {', '.join(names)} on {device}")
        tok = load_tokenizer(path)
        model = load_model(path, device, dtype=pick_dtype(device))
        eot = end_of_turn_text(tok)
        zero_shot = [n for n in names if not specs[n][1]]
        if args.gpu_bench and device.startswith("cuda") and zero_shot:
            # measured first, on a freshly loaded model: after large batched runs the numbers come out inflated
            bench_rows = next(iter(splits.values()))[: args.gpu_bench]
            prompts = [chat_prompt(tok, r["text"]) for r in bench_rows]
            caps = [min(args.cap_max, int(1.3 * len(tok(to_json(r["target"]) + eot, add_special_tokens=False)["input_ids"])) + 64)
                    for r in bench_rows]
            for n in zero_shot:
                speed.setdefault("GPU", {})[n] = measure_latency(model, tok, prompts, caps)
                print(f"  {n} GPU batch-1: {speed['GPU'][n]['seconds_per_invoice']:.2f} s / invoice")
        for name in names:
            one = specs[name][1]
            for sp, rows in splits.items():
                prompts = [chat_prompt(tok, r["text"], shot if one else None) for r in rows]
                gold_lens = [len(x) for x in tok([to_json(r["target"]) + eot for r in rows],
                                                  add_special_tokens=False)["input_ids"]]
                caps = [min(args.cap_max, int(math.ceil(args.cap_factor * g)) + args.cap_extra) for g in gold_lens]

                def prog(d, n, _name=name, _sp=sp):
                    print(f"\r  {_name} / {_sp}: {d}/{n}", end="", flush=True)

                preds = generate(model, tok, prompts, caps, batch_size=args.batch_size, progress=prog)
                print()
                recs = score_rows(rows, preds)
                all_recs[sp][name] = recs
                write_jsonl(os.path.join(args.out, f"predictions_{name}_{sp}.jsonl"), recs)
                o = aggregate(recs)
                print(f"  {name:16s} {sp:12s} usable {o['usable_json']}%  field acc {o['mean_field_accuracy']}%  "
                      f"100% correct {o['fully_correct']}%  straight-through {o['straight_through']}%")
        del model
        gc.collect()
        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    if args.cpu_bench and "finetuned" in specs:
        path = specs["finetuned"][0]
        print(f"\n=== CPU benchmark ({args.cpu_bench} invoices, batch 1, fp32) for {path}")
        tok = load_tokenizer(path)
        model = load_model(path, "cpu", dtype=torch.float32)
        eot = end_of_turn_text(tok)
        bench_rows = next(iter(splits.values()))[: args.cpu_bench]
        prompts = [chat_prompt(tok, r["text"]) for r in bench_rows]
        caps = [min(args.cap_max, int(1.3 * len(tok(to_json(r["target"]) + eot, add_special_tokens=False)["input_ids"])) + 64)
                for r in bench_rows]
        speed.setdefault(f"CPU ({torch.get_num_threads()} threads)", {})["finetuned"] = measure_latency(model, tok, prompts, caps)
        print(f"  CPU batch-1: {list(speed.values())[-1]['finetuned']['seconds_per_invoice']:.2f} s / invoice")
    return all_recs, speed


def load_predictions(args, splits) -> dict:
    all_recs = {sp: {} for sp in splits}
    for fn in os.listdir(args.out):
        if fn.startswith("predictions_") and fn.endswith(".jsonl"):
            stem = fn[len("predictions_"):-len(".jsonl")]
            for sp in splits:
                if stem.endswith("_" + sp):
                    name = stem[: -len(sp) - 1]
                    recs = read_jsonl(os.path.join(args.out, fn))
                    # re-score in case matching rules changed
                    rows = {r["id"]: r for r in splits[sp]}
                    rescored = score_rows([rows[r["id"]] for r in recs if r["id"] in rows],
                                          [{"raw": r["raw"], "n_tokens": r.get("n_tokens"), "hit_cap": r.get("hit_cap"),
                                            "batch_seconds": r.get("latency")} for r in recs if r["id"] in rows])
                    all_recs[sp][name] = rescored
    return all_recs


def main():
    args = parse_args()
    os.makedirs(args.out, exist_ok=True)
    splits = load_splits(args)
    if not splits:
        raise SystemExit("no test splits found; run build_dataset.py first")
    speed = {}
    if args.from_predictions:
        all_recs = load_predictions(args, splits)
        old = os.path.join(args.out, "results.json")
        if os.path.exists(old):
            with open(old, encoding="utf-8") as f:
                speed = json.load(f).get("speed", {})
    else:
        all_recs, speed = run_models(args, splits)

    systems = []
    for sp in all_recs.values():
        for s in sp:
            if s not in systems:
                systems.append(s)
    order = ["base_zero_shot", "base_one_shot"]
    systems = [s for s in order if s in systems] + [s for s in systems if s not in order and s != "finetuned"] + \
              (["finetuned"] if "finetuned" in systems else [])
    results = {
        "meta": {"created": dt.datetime.now().isoformat(timespec="seconds"), "base_model": args.base,
                 "finetuned": args.finetuned, "splits": {k: len(v) for k, v in splits.items()},
                 "cap_rule": f"{args.cap_factor} x gold tokens + {args.cap_extra}", "limit": args.limit},
        "systems": systems,
        "system_labels": {s: SYSTEM_LABELS.get(s, s) for s in systems},
        "results": {sp: {sy: summarise(recs) for sy, recs in d.items()} for sp, d in all_recs.items() if d},
        "check_failures": {sp: {sy: check_failure_rates(recs) for sy, recs in d.items()} for sp, d in all_recs.items()},
        "speed": speed,
        "examples": pick_examples(splits, all_recs, systems, args.n_examples, args.seed),
    }
    with open(os.path.join(args.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=1)
    write_report(results, os.path.join(args.out, "report.html"))
    print(f"\nwrote {args.out}/results.json and {args.out}/report.html")


if __name__ == "__main__":
    main()
