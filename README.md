# GST invoice extraction with a 270M model

Fine-tune `google/gemma-3-270m-it`, a model small enough for a laptop CPU, to turn messy Indian GST invoice text
into clean, structured JSON, and measure the before/after honestly: same model, same prompt, same invoices.

Everything runs locally (developed on an RTX 5080 16 GB with a Ryzen 7 9850X3D). No invoice, synthetic or real,
needs to leave the machine.

## Results so far (synthetic test sets)

Greedy decoding, identical prompt for every system, test invoices use names, products and places never seen in
training. "Unseen layouts" are two layout families held out of training entirely.

| Test set | System | Field accuracy | Invoices 100% correct | Auto-approved by checks | Accuracy among auto-approved |
|---|---|---|---|---|---|
| Seen layouts (500) | Base model, zero-shot | 17.0% | 0% | 0% | – |
| | **Fine-tuned** | **98.3%** | **84.8%** | **85.0%** | **97.2%** |
| | Fine-tuned, GGUF Q8_0 (CPU) | 98.5% | 85.6% | 86.0% | 97.0% |
| Unseen layouts (200) | Base model, zero-shot | 28.8% | 0% | 0% | – |
| | **Fine-tuned** | **87.4%** | **67.0%** | **70.5%** | **93.6%** |
| OCR-corrupted text (100) | Base model, zero-shot | 16.9% | 0% | 0% | – |
| | **Fine-tuned** | **90.9%** | **27.0%** | **46.0%** | **52.2%** |

Speed at batch size 1: **2.1 s per invoice on the CPU** with llama.cpp Q8_0 (292 MB), 5.9 s on the GPU with
Hugging Face. Fine-tuning takes about 27 minutes on the RTX 5080.

The headline number still has to come from **real invoices** (section 5). The one-shot base model is also
reported: it copies the worked example for most invoices, which the "values found in the invoice" check catches.

## Trained model

The fine-tuned weights are on Hugging Face (private, ask for access):
[aryankhilwani/gemma3-270m-gst-invoice-extraction](https://huggingface.co/aryankhilwani/gemma3-270m-gst-invoice-extraction).
It holds the Transformers checkpoint, the Q8_0 GGUF for llama.cpp on a CPU, the exact prompt (`prompt.txt`) and a
model card with usage code. The weights are a Gemma derivative, so the
[Gemma Terms of Use](https://ai.google.dev/gemma/terms) apply.

To use it with this repository instead of training your own, pass the repo id wherever a model path is expected:

```powershell
python evaluate.py --finetuned aryankhilwani/gemma3-270m-gst-invoice-extraction
python demo_app.py --finetuned aryankhilwani/gemma3-270m-gst-invoice-extraction
```

## How it works

- **Synthetic data** (`gst/generator.py`, `gst/layouts.py`): valid GSTINs (mod-36 checksum), correct CGST/SGST vs
  IGST logic, GST rates by invoice date (before and after GST 2.0 on 22 Sep 2025), multi-rate and long (20–40
  line) invoices, deliberately absent fields, traps (ship-to party, PO/challan/e-way numbers, Ack No, HSN
  summaries, MRP columns, balance due, cash tendered), OCR-style label noise, and 13 layout families across 5
  styles (standard, key-value, message, receipt, OCR). Train and test use disjoint entity pools; training also
  mixes in generated names and product codes so the model learns to copy rather than recall.
- **Output contract** (`gst/schema.py`): one JSON schema and one prompt shared by data, training, evaluation and
  the demo. Missing information is `null`; money is plain numbers; taxes are rupee amounts.
- **Training** (`train.py`): full fine-tune, loss on answer tokens only (computed in chunks so the 262k-vocab
  output layer is never materialised for the whole sequence), end-of-turn token on every target, token-budget
  batches, bf16 autocast with fp32 master weights.
- **Business-rule checks** (`gst/validate.py`): required fields, GSTIN checksum, tax type vs place of supply,
  line items add up, tax adds up, total adds up, and every extracted value is found in the invoice text. An
  invoice that passes all checks is auto-approved; anything else goes to a human.
- **Evaluation** (`evaluate.py`): lenient parsing for every model, per-invoice generation cap (1.3 × gold tokens
  + 64, the same for every model), per-field accuracy, false-fill rate, straight-through rate, breakdowns by style,
  layout and line-item count, randomly picked side-by-side examples, static HTML report.

## Layout

| Path | What it is |
|---|---|
| `gst/` | Shared code: schema + prompt, GSTIN, states, entity pools, generated names, product catalogue, generator, 13 layout families, validator, parser, metrics, report, model helpers |
| `build_dataset.py` | Generates `data/{train,val,test,test_unseen,test_ocr}.jsonl` (seeded, so not committed) |
| `data/one_shot.json` | The fixed worked example for the one-shot baseline (committed so the baseline stays comparable) |
| `train.py` | Full fine-tune → `outputs/<name>/` |
| `evaluate.py` | Base zero-shot / one-shot vs fine-tuned on every test set → `results/report.html` |
| `evaluate_gguf.py` | Quantised GGUF models via llama.cpp on the CPU, with identical scoring, plus batch-1 latency |
| `demo_app.py` | Gradio side-by-side demo with business-rule badges (127.0.0.1 only) |
| `real_invoices.py` | PDF → text, label templates, label checks → `data/test_real.jsonl` |
| `tests/` | Unit tests for everything that does not need a model |

`data/*.jsonl`, `data/real/`, `outputs/`, `results/` and `tools/` are git-ignored: they are generated, large, or
hold client data.

## 1. Set up

Tested with Python 3.14.7, torch 2.11.0+cu128, transformers 5.23.0, gradio 6.32.0 on Windows 11.

```powershell
py -3.14 -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
python -c "import torch; print(torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

Blackwell GPUs (RTX 50xx) need a CUDA 12.8+ build of torch. If PowerShell blocks `Activate.ps1`, call
`.venv\Scripts\python.exe` directly.

Gemma is gated: open <https://huggingface.co/google/gemma-3-270m-it>, accept the licence, then run
`hf auth login` and paste a read token.

## 2. Data

```powershell
python build_dataset.py --tokenizer google/gemma-3-270m-it
```

Prints split sizes, line-item counts, absent-field and multi-rate counts, real token lengths and how many examples
exceed `--max_len` (they are dropped by `train.py`, never truncated). Takes about a minute with the tokenizer.
`data/one_shot.json` is kept as is; pass `--new_one_shot` only if you want a different worked example.

## 3. Trial run first (about 15 minutes)

```powershell
python train.py --max_steps 200 --out outputs/trial
python evaluate.py --finetuned outputs/trial --splits test --limit 50 --systems base_zero_shot,finetuned --out results/trial
```

Check: loss falls, peak memory is reported, the fine-tuned outputs end right after the JSON, and
`results/trial/report.html` opens.

## 4. Full run (about 30 minutes training, 15 minutes evaluation)

```powershell
python train.py                              # -> outputs/gemma3-270m-gst
python evaluate.py --batch_size 64 --cpu_bench 10
```

`results/report.html` is the client-facing report, `results/results.json` holds every number and
`results/predictions_*.jsonl` every raw output. Rebuild the report from saved predictions (no model needed) with
`python evaluate.py --from_predictions`. Generation batches are capped at ~131k padded tokens: very large batches
of long invoices made the Windows display driver reset the GPU.

## 5. Real invoices (the headline number)

1. Put 50–100 invoices (PDFs or text) in `data/real/`. Client invoices only with written permission.
2. `python real_invoices.py text` (digital PDFs → `.txt` via pdftotext; scans need OCR first).
3. Mask personal data in each `.txt` (names of individuals, phone numbers, private addresses).
4. `python real_invoices.py template`, then fill each `<name>.label.json` by hand from the masked text.
5. `python real_invoices.py check` until there are no errors; read every warning.
6. Re-run `python evaluate.py`: the report then leads with the real-invoice result.

Labelling rules (same as the training targets):
- money as plain numbers; `cgst`/`sgst`/`igst` are rupee amounts, `0.0` when not applicable
- `line_items[].amount` = taxable amount of the line, before tax, after line discount
- `total_amount` = final payable after round-off
- `invoice_date` as `YYYY-MM-DD` (Indian invoices are day-first)
- `place_of_supply` only if the invoice prints one; state name only (`"Maharashtra"`)
- anything not printed is `null`; never infer
- do **not** pre-fill labels with the model

## 6. Quantise and re-check (llama.cpp, CPU)

Get llama.cpp (build b12606 was used; CPU binaries plus the matching source for the converter) and the converter's
tokenizer dependency:

```powershell
gh release download b12606 -R ggml-org/llama.cpp -p "llama-b12606-bin-win-cpu-x64.zip" -D tools/llama-bin
gh release download b12606 -R ggml-org/llama.cpp --archive zip -D tools/llama-src
# unzip both in place, then:
pip install "sentencepiece>=0.1.98,<0.3.0"
```

The Gemma 3 converter prefers the SentencePiece `tokenizer.model`, which the fine-tuned checkpoint does not save,
so stage a copy with the base model's:

```powershell
mkdir tools\gguf\staging
copy outputs\gemma3-270m-gst\*.json tools\gguf\staging\
copy outputs\gemma3-270m-gst\model.safetensors tools\gguf\staging\
copy outputs\gemma3-270m-gst\chat_template.jinja tools\gguf\staging\
python -c "from huggingface_hub import hf_hub_download as d; import shutil; shutil.copy(d('google/gemma-3-270m-it','tokenizer.model'), r'tools\gguf\staging\tokenizer.model')"

python tools\llama-src\llama.cpp-b12606\convert_hf_to_gguf.py tools\gguf\staging --outtype bf16 --outfile tools\gguf\gst-270m-bf16.gguf
tools\llama-bin\llama-quantize.exe tools\gguf\gst-270m-bf16.gguf tools\gguf\gst-270m-Q8_0.gguf Q8_0
tools\llama-bin\llama-quantize.exe tools\gguf\gst-270m-bf16.gguf tools\gguf\gst-270m-Q4_K_M.gguf Q4_K_M
```

Then check and evaluate:

```powershell
python evaluate_gguf.py --parity tools\gguf\gst-270m-bf16.gguf          # BF16 GGUF vs HF on 30 invoices
python evaluate_gguf.py --model gguf_q8_0=tools\gguf\gst-270m-Q8_0.gguf --model gguf_q4_k_m=tools\gguf\gst-270m-Q4_K_M.gguf
python evaluate.py --from_predictions                                    # adds them to results/report.html
```

`evaluate_gguf.py` runs `llama-server` on 127.0.0.1, sends the same prompt token ids as `evaluate.py`, decodes
greedily with the same per-invoice cap, and scores with the same parser, metrics and checks. Q8_0 matched the
full-precision model's accuracy; Q4_K_M saves little space (the 262k-token embedding table stays at higher
precision) and costs some accuracy on unseen layouts, so Q8_0 is the one to deploy.

## 7. Demo

```powershell
python demo_app.py
```

Opens on <http://127.0.0.1:7860>, never on a public link. *Generate a new unseen invoice* uses entities and
products never seen in training; *unseen layout* uses the two held-out layout families. When an invoice was
generated, every field is marked right or wrong against the answer key; any edit to the text turns the key off.
Test the client's sample invoices privately before the meeting.

## Tests

```powershell
python -m unittest discover -s tests -v
```

Covers the GSTIN checksum, state and date handling, generator invariants (every target value is printed in the
text, absent fields are not, ground truth passes every business rule including the values-found-in-text check,
train/test entity pools are disjoint), lenient parsing and repair (including OCR-corrupted digits inside
numbers), the copied-invoice check, and metrics.

## On a smaller GPU

6 GB (e.g. RTX 4050): `python train.py --batch_tokens 4096 --grad_accum 4 --optim adamw8bit`
(install `bitsandbytes`). T4: add `--precision fp32` (no bf16 on a T4; Gemma 3 is unstable in fp16).

## Licence notes

Gemma has its own terms (not Apache 2.0): commercial use is allowed and its prohibited-use policy passes on to
anyone you deploy for. For an Apache 2.0 model, train with `--model Qwen/Qwen3-0.6B`.
