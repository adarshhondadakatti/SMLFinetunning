"""Evaluate quantised GGUF models with llama.cpp on the CPU (plan section 9: "quantise and re-check accuracy").

    python evaluate_gguf.py --model gguf_q8_0=tools/gguf/gst-270m-Q8_0.gguf --model gguf_q4_k_m=tools/gguf/gst-270m-Q4_K_M.gguf
    python evaluate_gguf.py --parity tools/gguf/gst-270m-bf16.gguf      # BF16 GGUF vs the HF model, 30 invoices

Same prompt token ids as evaluate.py (tokenised with the HF tokenizer and sent as ids, so llama.cpp cannot add a
second <bos>), greedy decoding, same per-invoice cap (1.3 x gold tokens + 64), same parser, scoring and checks.
Predictions go into results/ next to the HF ones, CPU latency (batch size 1) into results/results.json, and the
report is rebuilt with `evaluate.py --from_predictions`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from evaluate import load_splits, score_rows, write_jsonl
from gst.metrics import aggregate
from gst.schema import to_json


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", default=[], help="NAME=PATH.gguf (repeatable)")
    ap.add_argument("--parity", default=None, help="GGUF to compare token-for-token with the HF fine-tuned model")
    ap.add_argument("--hf_model", default="outputs/gemma3-270m-gst", help="HF checkpoint: tokenizer (and parity)")
    ap.add_argument("--server", default="tools/llama-bin/llama-server.exe")
    ap.add_argument("--data", default="data")
    ap.add_argument("--splits", default="test,test_unseen,test_ocr")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--parallel", type=int, default=8, help="concurrent server slots")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--slot_ctx", type=int, default=8192)
    ap.add_argument("--cpu_bench", type=int, default=10, help="invoices for batch-1 latency")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--out", default="results")
    return ap.parse_args()


class Server:
    def __init__(self, exe, model, port, parallel, threads, slot_ctx):
        self.url = f"http://127.0.0.1:{port}"
        exe, model = os.path.abspath(exe), os.path.abspath(model)
        cmd = [exe, "-m", model, "--host", "127.0.0.1", "--port", str(port), "-np", str(parallel),
               "-c", str(slot_ctx * parallel), "-t", str(threads), "--no-webui"]
        self.log = open(model + ".server.log", "w", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdout=self.log, stderr=subprocess.STDOUT)
        for _ in range(240):
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited; see {model}.server.log")
            time.sleep(0.5)
        raise RuntimeError("llama-server did not become healthy")

    def complete(self, ids: list[int], cap: int) -> dict:
        body = json.dumps({"prompt": ids, "n_predict": cap, "temperature": 0, "top_k": 1, "cache_prompt": False,
                           "stream": False}).encode()
        req = urllib.request.Request(self.url + "/completion", data=body, headers={"Content-Type": "application/json"})
        t0 = time.perf_counter()
        with urllib.request.urlopen(req, timeout=3600) as r:
            res = json.loads(r.read())
        res["_seconds"] = time.perf_counter() - t0
        return res

    def close(self):
        self.proc.terminate()
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.log.close()


def prompts_and_caps(tok, rows):
    from gst.modeling import chat_prompt, end_of_turn_text
    eot = end_of_turn_text(tok)
    ids = tok([chat_prompt(tok, r["text"]) for r in rows], add_special_tokens=False)["input_ids"]
    gold = tok([to_json(r["target"]) + eot for r in rows], add_special_tokens=False)["input_ids"]
    caps = [min(6144, int(math.ceil(1.3 * len(g))) + 64) for g in gold]
    return ids, caps


def to_pred(res: dict, cap: int) -> dict:
    n = res.get("tokens_predicted", 0)
    stopped_by_limit = res.get("stop_type") == "limit" or (not res.get("stopped_eos", True) and n >= cap)
    return {"raw": res.get("content", ""), "n_tokens": n, "hit_cap": bool(stopped_by_limit),
            "batch_seconds": None}


def run_split(server, ids, caps, parallel, progress=None):
    preds = [None] * len(ids)
    with ThreadPoolExecutor(max_workers=parallel) as ex:
        futs = {ex.submit(server.complete, i, c): k for k, (i, c) in enumerate(zip(ids, caps))}
        for done, f in enumerate(as_completed(futs), 1):
            k = futs[f]
            preds[k] = to_pred(f.result(), caps[k])
            if progress:
                progress(done, len(ids))
    return preds


def latency(server, ids, caps) -> dict:
    secs, toks, tps = [], 0, []
    for i, c in zip(ids, caps):
        r = server.complete(i, c)
        secs.append(r["_seconds"])
        toks += r.get("tokens_predicted", 0)
        tps.append(r.get("timings", {}).get("predicted_per_second", 0.0))
    return {"n": len(secs), "seconds_per_invoice": sum(secs) / len(secs), "tokens_per_second": sum(tps) / len(tps)}


def parity(args, tok, splits):
    """Greedy BF16 GGUF output vs greedy HF output on the same invoices: should be (almost) identical."""
    import torch
    from gst.modeling import generate, load_model
    rows = splits["test"][:30]
    ids, caps = prompts_and_caps(tok, rows)
    model = load_model(args.hf_model, "cuda" if torch.cuda.is_available() else "cpu")
    hf = generate(model, tok, tok.batch_decode(ids), caps, batch_size=16)
    del model
    srv = Server(args.server, args.parity, args.port, args.parallel, args.threads, args.slot_ctx)
    try:
        gg = run_split(srv, ids, caps, args.parallel)
    finally:
        srv.close()
    same = sum(a["raw"].strip() == b["raw"].strip() for a, b in zip(hf, gg))
    print(f"parity: {same}/{len(rows)} outputs identical between HF and {os.path.basename(args.parity)}")
    for a, b, r in zip(hf, gg, rows):
        if a["raw"].strip() != b["raw"].strip():
            k = next((i for i, (x, y) in enumerate(zip(a["raw"], b["raw"])) if x != y), min(len(a["raw"]), len(b["raw"])))
            print(f"  {r['id']}: first difference at char {k}: HF {a['raw'][max(0, k - 30):k + 30]!r}")
            print(f"  {' ' * len(r['id'])}  {'':27s} GGUF {b['raw'][max(0, k - 30):k + 30]!r}")


def main():
    args = parse_args()
    from gst.modeling import load_tokenizer
    tok = load_tokenizer(args.hf_model)
    splits = load_splits(args)
    if args.parity:
        parity(args, tok, splits)
        return
    os.makedirs(args.out, exist_ok=True)
    speed = {}
    for spec in args.model:
        name, path = spec.split("=", 1)
        print(f"\n=== {name}: {path} ({args.parallel} slots, {args.threads} threads)")
        srv = Server(args.server, path, args.port, args.parallel, args.threads, args.slot_ctx)
        try:
            if args.cpu_bench:
                b_ids, b_caps = prompts_and_caps(tok, splits["test"][: args.cpu_bench])
                speed[name] = latency(srv, b_ids, b_caps)
                print(f"  CPU batch-1: {speed[name]['seconds_per_invoice']:.2f} s / invoice, "
                      f"{speed[name]['tokens_per_second']:.0f} tok/s")
            for sp, rows in splits.items():
                ids, caps = prompts_and_caps(tok, rows)
                t0 = time.time()
                preds = run_split(srv, ids, caps, args.parallel,
                                  lambda d, n, _s=sp: print(f"\r  {name} / {_s}: {d}/{n}", end="", flush=True))
                print(f"  ({time.time() - t0:.0f}s)")
                recs = score_rows(rows, preds)
                write_jsonl(os.path.join(args.out, f"predictions_{name}_{sp}.jsonl"), recs)
                o = aggregate(recs)
                print(f"  {name:12s} {sp:12s} usable {o['usable_json']}%  field acc {o['mean_field_accuracy']}%  "
                      f"100% correct {o['fully_correct']}%  straight-through {o['straight_through']}%")
        finally:
            srv.close()
    res_path = os.path.join(args.out, "results.json")
    if speed and os.path.exists(res_path):
        with open(res_path, encoding="utf-8") as f:
            res = json.load(f)
        res.setdefault("speed", {}).setdefault(f"CPU llama.cpp ({args.threads} threads)", {}).update(speed)
        with open(res_path, "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
    print("\nnow run: python evaluate.py --from_predictions   (rebuilds results.json and report.html)")


if __name__ == "__main__":
    sys.exit(main())
