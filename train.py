"""Full fine-tune of a small causal LM on the GST extraction data (plan sections 4 and 6).

    # 200-step trial run first (catches template, EOS and memory problems in minutes)
    python train.py --max_steps 200 --out outputs/trial
    # full run
    python train.py

Design
- prompt = tokenizer.apply_chat_template(user turn, add_generation_prompt=True): identical to evaluation/demo
- target = compact JSON + the model's end-of-turn token, so the fine-tuned model stops after the JSON
- loss on answer tokens only, computed in chunks with checkpointing, so the ~262k-vocab output layer is never
  materialised for the whole sequence
- length-grouped token-budget micro-batches; loss normalised by the number of answer tokens in each
  optimizer step (exact across gradient accumulation)
- bf16 autocast with fp32 master weights where supported (RTX 5080 / L4 / A100); plain fp32 on a T4
- examples longer than --max_len are dropped, never truncated
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from gst.modeling import chat_prompt, end_of_turn_text, load_model, load_tokenizer, stop_token_ids
from gst.schema import to_json


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="google/gemma-3-270m-it")
    ap.add_argument("--train", default="data/train.jsonl")
    ap.add_argument("--val", default="data/val.jsonl")
    ap.add_argument("--out", default="outputs/gemma3-270m-gst")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--min_lr_ratio", type=float, default=0.0, help="cosine floor as a fraction of --lr")
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--batch_tokens", type=int, default=16384,
                    help="padded tokens per micro-batch (RTX 4050 6 GB: 4096)")
    ap.add_argument("--grad_accum", type=int, default=1, help="micro-batches per optimizer step (6 GB: 4)")
    ap.add_argument("--max_len", type=int, default=8192)
    ap.add_argument("--max_steps", type=int, default=0, help="stop after this many optimizer steps (trial run)")
    ap.add_argument("--limit_train", type=int, default=0)
    ap.add_argument("--precision", choices=["auto", "bf16", "fp32"], default="auto")
    ap.add_argument("--optim", choices=["adamw", "adamw8bit"], default="adamw")
    ap.add_argument("--no_grad_ckpt", action="store_true")
    ap.add_argument("--loss_chunk", type=int, default=1024, help="answer tokens per loss chunk")
    ap.add_argument("--attn", default="sdpa", help="sdpa or eager")
    ap.add_argument("--eval_every", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--save_dtype", choices=["bf16", "fp32"], default="bf16")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def read_jsonl(path: str, limit: int = 0) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
                if limit and len(rows) >= limit:
                    break
    return rows


def tokenize(rows: list[dict], tok, eot: str, max_len: int) -> tuple[list[tuple[list[int], list[int]]], int]:
    prompts = [chat_prompt(tok, r["text"]) for r in rows]
    answers = [to_json(r["target"]) + eot for r in rows]
    p_ids = tok(prompts, add_special_tokens=False)["input_ids"]
    a_ids = tok(answers, add_special_tokens=False)["input_ids"]
    out, dropped = [], 0
    for p, a in zip(p_ids, a_ids):
        if len(p) + len(a) > max_len:
            dropped += 1
            continue
        out.append((p, a))
    return out, dropped


def make_batches(lengths: list[int], batch_tokens: int, rng: random.Random, pool: int = 512) -> list[list[int]]:
    """Shuffle, sort within pools of similar length, pack greedily under a padded-token budget."""
    idx = list(range(len(lengths)))
    rng.shuffle(idx)
    batches = []
    for k in range(0, len(idx), pool):
        chunk = sorted(idx[k:k + pool], key=lambda i: lengths[i])
        cur, cur_max = [], 0
        for i in chunk:
            new_max = max(cur_max, lengths[i])
            if cur and new_max * (len(cur) + 1) > batch_tokens:
                batches.append(cur)
                cur, new_max = [], lengths[i]
            cur.append(i)
            cur_max = new_max
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(batch: list[int], examples, pad_id: int, device: str):
    L = max(len(examples[i][0]) + len(examples[i][1]) for i in batch)
    L = (L + 7) // 8 * 8
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), L), -100, dtype=torch.long)
    attn = torch.zeros((len(batch), L), dtype=torch.long)
    for j, i in enumerate(batch):
        p, a = examples[i]
        seq = p + a
        ids[j, :len(seq)] = torch.tensor(seq)
        labels[j, len(p):len(seq)] = torch.tensor(a)
        attn[j, :len(seq)] = 1
    return ids.to(device), attn.to(device), labels.to(device)


def _ce_sum(h, y, w, b, softcap):
    logits = F.linear(h, w, b).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    return F.cross_entropy(logits, y, reduction="sum")


def answer_loss_sum(model, ids, attn, labels, chunk: int, grad: bool):
    """Sum of token losses over answer positions, and the number of answer tokens."""
    decoder = model.get_decoder() if hasattr(model, "get_decoder") else model.model
    hidden = decoder(input_ids=ids, attention_mask=attn, use_cache=False).last_hidden_state
    h = hidden[:, :-1]
    y = labels[:, 1:]
    mask = y != -100
    hs, ys = h[mask], y[mask]
    head = model.get_output_embeddings()
    softcap = getattr(model.config, "final_logit_softcapping", None)
    total = hs.new_zeros((), dtype=torch.float32)
    for i in range(0, hs.shape[0], chunk):
        args = (hs[i:i + chunk], ys[i:i + chunk], head.weight, head.bias, softcap)
        total = total + (checkpoint(_ce_sum, *args, use_reentrant=False) if grad else _ce_sum(*args))
    return total, ys.numel()


def lr_lambda_factory(total_steps: int, warmup: int, min_ratio: float):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
    return f


@torch.no_grad()
def evaluate_loss(model, examples, pad_id, args, use_bf16) -> float:
    model.eval()
    lengths = [len(p) + len(a) for p, a in examples]
    batches = make_batches(lengths, args.batch_tokens, random.Random(0))
    tot, n = 0.0, 0
    for b in batches:
        ids, attn, labels = collate(b, examples, pad_id, args.device)
        with torch.autocast(device_type="cuda" if args.device.startswith("cuda") else "cpu",
                            dtype=torch.bfloat16, enabled=use_bf16):
            s, k = answer_loss_sum(model, ids, attn, labels, args.loss_chunk, grad=False)
        tot += s.item()
        n += k
    model.train()
    return tot / max(1, n)


def main():
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    os.makedirs(args.out, exist_ok=True)
    cuda = args.device.startswith("cuda")
    use_bf16 = cuda and torch.cuda.is_bf16_supported() and args.precision in ("auto", "bf16")
    if args.precision == "bf16" and not use_bf16:
        raise SystemExit("bf16 requested but not supported on this device (a T4 needs --precision fp32)")
    if cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    print(f"loading {args.model} on {args.device} (master weights fp32, autocast bf16={use_bf16})")
    tok = load_tokenizer(args.model)
    model = load_model(args.model, args.device, dtype=torch.float32, attn=args.attn)
    model.config.use_cache = False
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    eot = end_of_turn_text(tok)
    print(f"end-of-turn token: {eot!r} -> ids {tok(eot, add_special_tokens=False)['input_ids']}")

    t0 = time.time()
    train_ex, dropped = tokenize(read_jsonl(args.train, args.limit_train), tok, eot, args.max_len)
    val_ex, vdrop = tokenize(read_jsonl(args.val), tok, eot, args.max_len)
    lengths = [len(p) + len(a) for p, a in train_ex]
    n_answer = sum(len(a) for _, a in train_ex)
    print(f"tokenised {len(train_ex)} train / {len(val_ex)} val examples in {time.time() - t0:.0f}s; "
          f"dropped {dropped} train + {vdrop} val over --max_len {args.max_len}; "
          f"mean length {sum(lengths) / len(lengths):.0f}, max {max(lengths)}, answer tokens {n_answer:,}")
    if max(lengths) > args.batch_tokens:
        print(f"note: longest example ({max(lengths)}) exceeds --batch_tokens; it gets a micro-batch of its own")

    # pre-plan every epoch's batches so the LR schedule knows the exact number of steps
    rng = random.Random(args.seed)
    full_epochs = math.ceil(args.epochs)
    epoch_batches = [make_batches(lengths, args.batch_tokens, rng) for _ in range(full_epochs)]
    if args.epochs < full_epochs:
        frac = args.epochs - (full_epochs - 1)
        epoch_batches[-1] = epoch_batches[-1][: max(1, int(len(epoch_batches[-1]) * frac))]
    steps_per_epoch = [math.ceil(len(b) / args.grad_accum) for b in epoch_batches]
    total_steps = sum(steps_per_epoch)
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    warmup = max(1, int(total_steps * args.warmup_ratio))
    ex_per_step = len(train_ex) * args.epochs / max(1, sum(steps_per_epoch))
    print(f"{sum(len(b) for b in epoch_batches)} micro-batches, {total_steps} optimizer steps "
          f"(~{ex_per_step:.1f} examples / step), warmup {warmup}")

    params = [p for p in model.parameters() if p.requires_grad]
    if args.optim == "adamw8bit":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(params, lr=args.lr, weight_decay=args.weight_decay)
    else:
        try:
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay, fused=cuda)
        except (RuntimeError, TypeError):
            opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda_factory(total_steps, warmup, args.min_lr_ratio))

    log_path = os.path.join(args.out, "train_log.jsonl")
    log = open(log_path, "w", encoding="utf-8")

    def emit(rec):
        log.write(json.dumps(rec) + "\n")
        log.flush()

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    step, t_start = 0, time.time()
    seen_tokens, seen_examples = 0, 0
    best_val = None
    run_loss, run_tok = 0.0, 0
    done = False
    for epoch, batches in enumerate(epoch_batches):
        for w in range(0, len(batches), args.grad_accum):
            window = batches[w:w + args.grad_accum]
            n_tok = sum(sum(len(train_ex[i][1]) for i in b) for b in window)
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for b in window:
                ids, attn, labels = collate(b, train_ex, tok.pad_token_id, args.device)
                with torch.autocast(device_type="cuda" if cuda else "cpu", dtype=torch.bfloat16, enabled=use_bf16):
                    loss_sum, _ = answer_loss_sum(model, ids, attn, labels, args.loss_chunk, grad=True)
                (loss_sum / n_tok).backward()
                step_loss += loss_sum.item()
                seen_tokens += int(attn.sum().item())
                seen_examples += len(b)
            gnorm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            step += 1
            run_loss += step_loss
            run_tok += n_tok
            if step % args.log_every == 0 or step == 1:
                el = time.time() - t_start
                mem = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0
                eta = el / step * (total_steps - step)
                rec = {"step": step, "epoch": round(epoch + w / len(batches), 3), "loss": run_loss / run_tok,
                       "lr": sched.get_last_lr()[0], "grad_norm": gnorm, "tok_per_s": seen_tokens / el,
                       "examples": seen_examples, "peak_mem_gb": round(mem, 2), "elapsed_s": round(el)}
                emit(rec)
                print(f"step {step:5d}/{total_steps}  loss {rec['loss']:.4f}  lr {rec['lr']:.2e}  "
                      f"gnorm {gnorm:.2f}  {rec['tok_per_s']:.0f} tok/s  mem {mem:.1f} GB  "
                      f"eta {eta / 60:.1f} min", flush=True)
                run_loss, run_tok = 0.0, 0
            if args.eval_every and step % args.eval_every == 0:
                vl = evaluate_loss(model, val_ex, tok.pad_token_id, args, use_bf16)
                best_val = vl if best_val is None else min(best_val, vl)
                emit({"step": step, "val_loss": vl})
                print(f"  val loss {vl:.4f}", flush=True)
            if step >= total_steps:
                done = True
                break
        if done:
            break

    vl = evaluate_loss(model, val_ex, tok.pad_token_id, args, use_bf16)
    emit({"step": step, "val_loss": vl, "final": True})
    elapsed = time.time() - t_start
    print(f"final val loss {vl:.4f}; {step} steps in {elapsed / 60:.1f} min")

    # save
    model.config.use_cache = True
    if args.save_dtype == "bf16":
        model.to(torch.bfloat16)
    model.generation_config.eos_token_id = stop_token_ids(tok, model)
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    summary = {
        "base_model": args.model, "steps": step, "total_steps_planned": total_steps, "epochs": args.epochs,
        "train_examples": len(train_ex), "dropped_over_max_len": dropped, "final_val_loss": vl,
        "best_val_loss": min(vl, best_val) if best_val is not None else vl, "minutes": round(elapsed / 60, 2),
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if cuda else None,
        "bf16_autocast": use_bf16, "end_of_turn": eot, "args": vars(args),
    }
    with open(os.path.join(args.out, "train_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    log.close()
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
