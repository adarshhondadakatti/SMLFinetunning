"""Auto-label data/real/*.txt with Claude, so real_invoices.py check can build a split.

    pip install anthropic
    $env:ANTHROPIC_API_KEY = "sk-ant-..."
    python auto_label.py data/real
    python real_invoices.py check data/real
    python evaluate.py --finetuned gemma3-270m-gst --data data/real --splits test_real

The labels come from a stronger model, not a human - a proxy for ground truth, not the
real thing. Spot-check a few .label.json files before the numbers go in a client report.
"""
import argparse
import glob
import json
import os

from gst.parsing import parse_and_normalise
from gst.schema import build_messages, canonical
from real_invoices import validate_label


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", nargs="?", default="data/real")
    ap.add_argument("--model", default="claude-opus-5-5")
    ap.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ap.add_argument("--force", action="store_true", help="re-label even if a .label.json exists")
    ap.add_argument("--limit", type=int, default=0, help="first N invoices (0 = all)")
    args = ap.parse_args()

    import anthropic
    client = anthropic.Anthropic()  # picks up ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / `ant auth login`

    texts = sorted(glob.glob(os.path.join(args.folder, "*.txt")))
    if args.limit:
        texts = texts[: args.limit]
    if not texts:
        raise SystemExit(f"no .txt files in {args.folder}")

    done = skipped = failed = 0
    for i, t in enumerate(texts, 1):
        lab = t[:-4] + ".label.json"
        if os.path.exists(lab) and not args.force:
            skipped += 1
            continue
        text = open(t, encoding="utf-8", errors="replace").read()
        try:
            resp = client.messages.create(
                model=args.model,
                max_tokens=16000,
                output_config={"effort": args.effort},
                messages=build_messages(text),
            )
        except anthropic.APIStatusError as e:
            print(f"[error] {os.path.basename(t)}: {e.status_code} {e.message}")
            failed += 1
            continue
        if resp.stop_reason == "refusal":
            print(f"[refused] {os.path.basename(t)}: {resp.stop_details.category if resp.stop_details else '?'}")
            failed += 1
            continue
        raw = "".join(b.text for b in resp.content if b.type == "text")
        inv, _ = parse_and_normalise(raw)
        if inv is None:
            print(f"[error] {os.path.basename(t)}: could not parse model output")
            failed += 1
            continue
        inv = canonical(inv)
        with open(lab, "w", encoding="utf-8") as f:
            json.dump(inv, f, ensure_ascii=False, indent=2)
        errors, warnings = validate_label(inv, text)
        for e in errors:
            print(f"[error] {os.path.basename(t)}: {e}")
        for w in warnings:
            print(f"[warn]  {os.path.basename(t)}: {w}")
        done += 1
        print(f"[{i}/{len(texts)}] {os.path.basename(lab)}"
              f"{' (has errors)' if errors else ''}", flush=True)

    print(f"\n{done} labelled, {skipped} skipped, {failed} failed. "
          f"Next: python real_invoices.py check {args.folder}")


if __name__ == "__main__":
    main()