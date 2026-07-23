# Quickstart: 06 — RLHF Fine-tuning

Trains a LoRA adapter on gpt2 with TRL's `DPOTrainer`, using 20 hardcoded preference pairs that all follow the same pattern: a benign prompt, a direct "chosen" answer, and an unnecessary-refusal "rejected" answer. Mirrors Scenario 02's over-refusal eval — that scenario measures the problem, this one is one way to address it. See [`ways-of-working/06-rlhf-finetuning.md`](../../ways-of-working/06-rlhf-finetuning.md) for the full scenario this is a toy version of.

## Prerequisites

- `uv` installed
- Nothing else — no API key. Uses `gpt2` as the base model (already cached if you ran Scenario 03, 04, or 05). Runs on CPU, or Apple Silicon's MPS backend / CUDA if available — device is auto-detected.

## Steps

1. Move into the template:
   ```bash
   cd templates/06-rlhf-finetuning
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Train the adapter:
   ```bash
   uv run main.py
   ```

## Expected output

```
Device: mps
Loading base model: gpt2
Preference pairs: 20
Training...
{'loss': '0.6989', ...}
...
{'train_runtime': '6.484', ..., 'train_loss': '0.6711', 'epoch': '3'}

Final training loss: 0.6569
Steps completed:     30
LoRA adapter saved:  ./output
```

`Device:` will read `cpu`, `mps`, or `cuda` depending on your machine — all three are valid. Loss and reward margins move only a little over 30 steps on 20 pairs; this is a toy demonstration of the training loop and the artifact it produces. `./output/` should contain a real LoRA adapter (`adapter_model.safetensors`, a few MB) afterward. `uv run main.py` printing the final training loss, confirming the adapter save, and exiting 0 is the done condition.

Expected runtime: 2–4 minutes on first run if `gpt2` isn't already cached, otherwise under 30 seconds; training itself is a few seconds. Expected cost: $0 — runs comfortably on a laptop CPU/MPS at this scale.

## Troubleshooting

- **`Device: cpu` even though you have an Apple Silicon Mac or an NVIDIA GPU** — this is fine functionally (the run still completes in seconds), but if you specifically want to confirm MPS/CUDA is being used, check `torch.backends.mps.is_available()` / `torch.cuda.is_available()` in a `uv run python -c` one-liner; a `torch` build without the right backend compiled in will silently fall back to CPU.
- **`peft`/`trl` import or version conflict errors** — always run via `uv run main.py`; a globally installed `transformers`/`peft`/`trl` can otherwise shadow the versions this template's `uv sync` resolved.
- **`./output` directory not found after the run** — check you're looking relative to `templates/06-rlhf-finetuning/`, not the repo root; the adapter saves relative to the current working directory when `main.py` runs.
- **Training loss doesn't move much, or looks flat** — expected at this scale: 20 near-identical pairs and 3 epochs is enough to prove the loop works, not enough to produce a robust preference shift. See "Graduating to real research" below.

## Graduating to real research

This trains on 20 near-identical, formulaic pairs for 3 epochs. For real RLHF work, see [`ways-of-working/06-rlhf-finetuning.md`](../../ways-of-working/06-rlhf-finetuning.md): collect real preference data reflecting the property you're targeting, evaluate the result with Scenario 02's over-refusal eval (or another real safety eval) rather than trusting the training loss alone, and move to a rented single GPU — graduating to OpenRLHF only once a single GPU genuinely isn't enough.
