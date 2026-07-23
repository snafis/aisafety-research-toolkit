# Quickstart: 04 — Causal Steering

Tests one hypothesis with one ablation: does gpt2-small's layer-10 MLP causally matter for recalling "the Eiffel Tower is in the city of ___"? Zero-ablates that MLP's output and measures the drop in the logit for " Paris". See [`ways-of-working/04-causal-steering.md`](../../ways-of-working/04-causal-steering.md) for the full scenario this is a toy version of.

## Prerequisites

- `uv` installed
- Nothing else — no API key, no GPU. Downloads `gpt2` (~550MB, ungated; already cached if you ran Scenario 03) and runs entirely on CPU.

## Steps

1. Move into the template:
   ```bash
   cd templates/04-causal-steering
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Run the ablation:
   ```bash
   uv run main.py
   ```

## Expected output

```
Loading gpt2-small...

Prompt:                  'The Eiffel Tower is located in the city of'
Target continuation:     ' Paris'
Hypothesis:              layer 10's MLP (blocks.10.hook_mlp_out) is causally
                          responsible for retrieving this fact

Baseline logit for ' Paris':  15.687
Ablated logit for ' Paris':   14.265
Effect size (drop):            1.422

Result: ablating layer 10's MLP substantially reduces the model's
confidence in ' Paris' — evidence the hypothesis is at least partly right.
```

`uv run main.py` printing the baseline/ablated logits, the effect size, and a one-line interpretation, and exiting 0 (in under 15 minutes) is the done condition.

Expected runtime: 2–4 minutes on first run (or instant if `gpt2` is already cached from Scenario 03), a few seconds afterward. Expected cost: $0.

## Troubleshooting

- **Slow or stalled model download** — same cause as Scenario 03: check connectivity to `huggingface.co`. Skip entirely if you've already run 03, 05, 06, or 07, since they share the same `gpt2` weights.
- **Effect size near zero or negative** — this specific ablation (layer 10, this exact prompt) is a known-good textbook example, so a near-zero effect usually means the hook didn't attach to the layer you expect. Confirm you're running the unmodified `main.py`, not a locally edited copy pointed at a different layer.
- **Import or version errors from `transformer_lens`** — always use `uv run main.py`; see [Scenario 03's troubleshooting](03-activation-probing.md#troubleshooting) for why a bare `python` invocation can pick up the wrong environment.

## Graduating to real research

This tests exactly one hand-picked layer against one hand-picked prompt. For real causal-steering work, see [`ways-of-working/04-causal-steering.md`](../../ways-of-working/04-causal-steering.md): form the hypothesis from an actual finding (e.g. Scenario 03's probing results) rather than a known textbook fact, test on a held-out set of prompts rather than one example, and use nnsight when you need patching across larger models than fit comfortably in TransformerLens.
