# 05 — SAE Training (hello world)

Trains a tiny sparse autoencoder (768 → 3072 features) on one layer of gpt2-small's residual stream, using a 40-sentence in-memory corpus and 32,768 training tokens — a couple of minutes on CPU instead of the hours-on-a-sustained-GPU real version. See `ways-of-working/05-sae-training.md` for the full scenario.

## Run it

```bash
uv sync
uv run main.py
```

No API key, no GPU required — downloads gpt2-small (~550MB, cached by Hugging Face after the first run) and trains entirely on CPU.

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

Exact numbers will vary run to run — SAE training is stochastic and this uses no fixed seed override. The reconstruction should explain the large majority of variance even at this toy scale; L0 (how many of the 3072 features are active per token) will stay fairly high, since a handful of training steps isn't enough to drive real sparsity — that's expected at this scale, not a bug.

## Expected runtime

- First run: 2–4 minutes (downloading gpt2-small, or instant if already cached from Scenario 03/04)
- Subsequent runs: well under 1 minute

## Expected cost

$0 — CPU only, no API calls. No GPU required at this scale, unlike the real scenario.

## Done condition

`uv run main.py` prints the final reconstruction metrics and exits 0, in under 30 minutes on a single GPU (in practice, well under a minute on CPU at this scale).

## Graduating to real research

This trains on 40 hardcoded sentences for a few thousand tokens. For real SAE work, see `ways-of-working/05-sae-training.md`: check the SAE Lens registry and Neuronpedia for an existing SAE before training your own, train on a large diverse corpus (~100M+ tokens) for genuine sparsity and feature quality, and move training to a sustained cloud GPU.

## Deliberate gaps at this scale

No W&B logging, no DVC, and no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all seven templates.
