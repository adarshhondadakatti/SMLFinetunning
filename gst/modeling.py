"""Model loading, chat template and batched greedy generation. Shared by train.py, evaluate.py and demo_app.py.

Every prompt goes through tokenizer.apply_chat_template, so training, evaluation and the demo see exactly the
same text (Gemma 3 has no system role; the schema and rules live in the single user turn).
"""
from __future__ import annotations

import time

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

from .schema import build_messages

_TV = tuple(int(x) for x in transformers.__version__.split(".")[:2] if x.isdigit())


def pick_dtype(device: str, precision: str = "auto") -> torch.dtype:
    if precision == "fp32":
        return torch.float32
    if precision == "bf16":
        return torch.bfloat16
    if device.startswith("cuda") and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32  # T4 / CPU: Gemma 3 is unstable in fp16, so never fp16


def load_tokenizer(path: str):
    tok = AutoTokenizer.from_pretrained(path)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def load_model(path: str, device: str = "cuda", dtype: torch.dtype | None = None, attn: str = "sdpa"):
    dtype = dtype or pick_dtype(device)
    kw = {"attn_implementation": attn}
    if _TV >= (4, 56):
        kw["dtype"] = dtype
    else:
        kw["torch_dtype"] = dtype
    model = AutoModelForCausalLM.from_pretrained(path, **kw)
    model.to(device)
    model.eval()
    return model


def chat_prompt(tok, text: str, shot: dict | None = None) -> str:
    """The exact prompt string (with generation prompt). enable_thinking=False turns Qwen3's thinking off and
    is ignored by templates that do not use it."""
    return tok.apply_chat_template(build_messages(text, shot), tokenize=False, add_generation_prompt=True,
                                   enable_thinking=False)


def end_of_turn_text(tok) -> str:
    """The token that closes an assistant turn in this model's template (<end_of_turn> for Gemma,
    <|im_end|> for Qwen). Appended to every training target so the fine-tuned model stops after the JSON."""
    msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "XYZZYX"}]
    s = tok.apply_chat_template(msgs, tokenize=False, enable_thinking=False)
    after = s.split("XYZZYX", 1)[1] if "XYZZYX" in s else ""
    eot = after.strip().split("\n")[0].strip() if after.strip() else ""
    return eot or tok.eos_token


def stop_token_ids(tok, model=None) -> list[int]:
    ids = set()
    eot = end_of_turn_text(tok)
    tid = tok.convert_tokens_to_ids(eot)
    if isinstance(tid, int) and tid != tok.unk_token_id:
        ids.add(tid)
    if tok.eos_token_id is not None:
        ids.add(tok.eos_token_id)
    if model is not None and getattr(model, "generation_config", None) is not None:
        e = model.generation_config.eos_token_id
        if isinstance(e, int):
            ids.add(e)
        elif isinstance(e, (list, tuple)):
            ids.update(int(x) for x in e)
    return sorted(ids)


def _token_batches(order: list[int], lengths: list[int], batch_size: int, max_batch_tokens: int) -> list[list[int]]:
    """Group indices so that batch_size * longest (prompt + cap) stays under max_batch_tokens.
    Long invoices get small batches, short ones full batches. (A batch of 64 x ~8k tokens made the Windows
    display driver reset the GPU.)"""
    batches, cur, cur_max = [], [], 0
    for i in order:
        new_max = max(cur_max, lengths[i])
        if cur and (len(cur) >= batch_size or new_max * (len(cur) + 1) > max_batch_tokens):
            batches.append(cur)
            cur, new_max = [], lengths[i]
        cur.append(i)
        cur_max = new_max
    if cur:
        batches.append(cur)
    return batches


@torch.inference_mode()
def generate(model, tok, prompts: list[str], max_new: list[int], batch_size: int = 16, progress=None,
             max_batch_tokens: int = 131072) -> list[dict]:
    """Greedy batched generation with a per-prompt token cap. Returns [{"raw", "n_tokens", "hit_cap"}]."""
    device = next(model.parameters()).device
    stops = stop_token_ids(tok, model)
    tok.padding_side = "left"
    n = len(prompts)
    order = sorted(range(n), key=lambda i: (max_new[i], len(prompts[i])))
    prompt_lens = [len(x) for x in tok(prompts, add_special_tokens=False)["input_ids"]]
    lengths = [p + c for p, c in zip(prompt_lens, max_new)]
    results: list[dict | None] = [None] * n
    done = 0
    for chunk in _token_batches(order, lengths, batch_size, max_batch_tokens):
        enc = tok([prompts[i] for i in chunk], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        cap = max(max_new[i] for i in chunk)
        gc = GenerationConfig(max_new_tokens=cap, do_sample=False, eos_token_id=stops,
                              pad_token_id=tok.pad_token_id)
        t0 = time.perf_counter()
        out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], generation_config=gc)
        elapsed = time.perf_counter() - t0
        gen = out[:, enc["input_ids"].shape[1]:].tolist()
        for row, i in zip(gen, chunk):
            ids = []
            stopped = False
            for t in row:
                if t in stops:
                    stopped = True
                    break
                if t == tok.pad_token_id and tok.pad_token_id not in stops:
                    continue
                ids.append(t)
            hit_cap = len(ids) >= max_new[i]
            ids = ids[:max_new[i]]
            results[i] = {"raw": tok.decode(ids, skip_special_tokens=True), "n_tokens": len(ids),
                          "hit_cap": hit_cap and not stopped, "batch_seconds": elapsed / len(chunk)}
        done += len(chunk)
        if progress:
            progress(done, n)
    return results  # type: ignore[return-value]


@torch.inference_mode()
def measure_latency(model, tok, prompts: list[str], max_new: list[int]) -> dict:
    """Batch-size-1 latency (the honest number for 'runs on a laptop')."""
    device = next(model.parameters()).device
    stops = stop_token_ids(tok, model)
    times, toks = [], 0
    for p, cap in zip(prompts, max_new):
        enc = tok(p, return_tensors="pt", add_special_tokens=False).to(device)
        gc = GenerationConfig(max_new_tokens=cap, do_sample=False, eos_token_id=stops, pad_token_id=tok.pad_token_id)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model.generate(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], generation_config=gc)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        toks += out.shape[1] - enc["input_ids"].shape[1]
    total = sum(times)
    return {"n": len(times), "seconds_per_invoice": total / max(1, len(times)),
            "tokens_per_second": toks / total if total else 0.0}
