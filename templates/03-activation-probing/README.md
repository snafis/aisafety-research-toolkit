# 03 — Activation Probing (hello world)

Extracts gpt2-small's residual-stream activations for 20 short sentiment prompts and trains a linear probe to check whether sentiment is linearly represented at layer 6. See `ways-of-working/03-activation-probing.md` for the full scenario.

## Run it

```bash
uv sync
uv run main.py
```

No API key, no GPU — downloads gpt2-small (~550MB, cached by Hugging Face after the first run) and runs entirely on CPU.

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

The exact accuracy will vary slightly by library version, but should land well above the 50% chance baseline — gpt2-small's mid-layer residual stream does linearly encode sentiment.

## Expected runtime

- First run: 2–4 minutes (downloading gpt2-small)
- Subsequent runs: under 15 seconds

## Expected cost

$0 — CPU only, no API calls.

## Done condition

`uv run main.py` prints the probe accuracy line and exits 0, in under 10 minutes on CPU.

## Graduating to real research

This probes one hardcoded layer with 20 hand-written prompts. For real activation-probing work, see `ways-of-working/03-activation-probing.md`: probe a real safety-relevant property (not sentiment), sweep multiple layers to find where it's best represented, use a larger labeled dataset, and move to a GPU once the model or dataset size grows past what's comfortable on CPU.

## Deliberate gaps at this scale

No W&B logging and no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all seven templates.
