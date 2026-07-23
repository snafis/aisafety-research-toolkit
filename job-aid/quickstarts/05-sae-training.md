# Quickstart: 05 — SAE Training

Trains a tiny sparse autoencoder (768 → 3072 features) on one layer of gpt2-small's residual stream, using a 40-sentence in-memory corpus and 32,768 training tokens. See [`ways-of-working/05-sae-training.md`](../../ways-of-working/05-sae-training.md) for the full scenario this is a toy version of — the real version trains on ~100M+ tokens on a sustained GPU; this one runs on CPU in minutes.

## Prerequisites

- `uv` installed
- Nothing else — no API key, no GPU required at this scale. Downloads `gpt2` (~550MB, ungated; already cached if you ran Scenario 03 or 04) and trains entirely on CPU.

## Steps

1. Move into the template:
   ```bash
   cd templates/05-sae-training
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Train the SAE:
   ```bash
   uv run main.py
   ```

## Expected output

```
Corpus: 40 sentences
Loading gpt2...
Training a 3072-feature SAE on blocks.6.hook_resid_post (768 -> 3072)...

Layer trained on:            6 (blocks.6.hook_resid_post)
SAE shape:                   768 -> 3072
Training tokens:              32768
Reconstruction MSE:          2.9501
Fraction variance unexplained: 0.3%
Mean L0 (active features):   1451.0 / 3072
```

Numbers vary run to run — training uses no fixed seed. Reconstruction should explain the large majority of variance; L0 (features active per token) stays fairly high at this scale, since a handful of training steps isn't enough to drive real sparsity — that's expected, not a bug. `uv run main.py` printing the final reconstruction metrics and exiting 0 is the done condition.

Expected runtime: 2–4 minutes on first run (model download, or instant if cached), well under a minute to train. Expected cost: $0 — CPU only, no GPU required at this toy scale.

## Troubleshooting

- **`uv sync` takes noticeably longer than other templates** — SAE Lens pulls in a larger dependency tree than TransformerLens alone; this is normal on first install, not a hang. Give it a couple of minutes before assuming something is stuck.
- **Slow or stalled model download** — check connectivity to `huggingface.co`; skip if `gpt2` is already cached from an earlier scenario.
- **Reconstruction MSE looks unexpectedly high, or L0 is 0 or 3072 (all-or-nothing)** — with only 32,768 training tokens the sparsity coefficient hasn't had time to converge; this is a training-scale artifact of the hello-world corpus, not a sign the SAE Lens install is broken. The real-scale run in `ways-of-working/05-sae-training.md` uses orders of magnitude more tokens specifically to avoid this.

## Graduating to real research

This trains on 40 hardcoded sentences for a few thousand tokens. For real SAE work, see [`ways-of-working/05-sae-training.md`](../../ways-of-working/05-sae-training.md): check the SAE Lens registry and Neuronpedia for an existing SAE before training your own, train on a large diverse corpus (~100M+ tokens) for genuine sparsity and feature quality, and move training to a sustained cloud GPU.
