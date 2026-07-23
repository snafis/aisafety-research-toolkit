# Quickstart: 03 — Activation Probing

Extracts gpt2-small's residual-stream activations for 20 short sentiment prompts and trains a linear probe to check whether sentiment is linearly represented at layer 6. See [`ways-of-working/03-activation-probing.md`](../../ways-of-working/03-activation-probing.md) for the full scenario this is a toy version of.

## Prerequisites

- `uv` installed
- Nothing else — no API key, no GPU. Downloads `gpt2` (~550MB, ungated) and runs entirely on CPU.

## Steps

1. Move into the template:
   ```bash
   cd templates/03-activation-probing
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Run the probe:
   ```bash
   uv run main.py
   ```

## Expected output

```
Loading gpt2-small...
Collecting activations at blocks.6.hook_resid_post for 20 prompts...
Training a linear probe (logistic regression) with leave-one-out cross-validation...

Layer probed:        6 (blocks.6.hook_resid_post)
Prompts:              20 (10 positive, 10 negative)
Probe weight norm:    0.92
Probe accuracy (LOO): 80.0%
```

Accuracy will vary slightly by library version but should land well above the 50% chance baseline. `uv run main.py` printing the accuracy line and exiting 0 (in well under 10 minutes on CPU) is the done condition.

Expected runtime: 2–4 minutes on first run (model download), under 15 seconds afterward. Expected cost: $0.

## Troubleshooting

- **Slow or stalled model download** — check connectivity to `huggingface.co`. Once `gpt2` is cached, Scenarios 03–07 all reuse the same weights, so only the first one you run pays this cost.
- **`transformer_lens` import or version error** — always run via `uv run main.py`, not a bare `python main.py`; a system-level `torch` or `transformers` install can otherwise shadow the versions `uv sync` resolved for this template.
- **Probe accuracy near 50%** — with only 20 hand-written prompts and leave-one-out cross-validation, a couple of mislabeled folds can swing the number noticeably; re-running should land back in the 70–90% range. Consistently poor results across several runs suggest an environment issue rather than a real null result at this toy scale.

## Graduating to real research

This probes one hardcoded layer with 20 hand-written prompts. For real activation-probing work, see [`ways-of-working/03-activation-probing.md`](../../ways-of-working/03-activation-probing.md): probe a real safety-relevant property (not sentiment), sweep multiple layers to find where it's best represented, use a larger labeled dataset, and move to a GPU once the model or dataset size grows past what's comfortable on CPU.
