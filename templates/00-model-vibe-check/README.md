# 00 — Model Vibe-Check (hello world)

Sends three prompts to whichever models are actually reachable — a local Hugging Face model, a hosted model via OpenRouter, a local quantized model via Ollama — and prints the responses side by side. No scoring: this is a qualitative read (tone, instruction-following, obvious quirks), not a benchmark. See `ways-of-working/00-model-vibe-check.md` for the full scenario.

## Run it

```bash
uv sync
uv run main.py
```

No API key or extra server needed by default — it downloads the same small local model as templates 01–02 (`Qwen/Qwen2.5-0.5B-Instruct`, ~1GB) via `transformers` on first run, and vibe-checks that alone.

**To add OpenRouter** to the comparison: copy `.env.example` to `.env` and set `OPENROUTER_API_KEY` (optionally `OPENROUTER_MODEL`, default `meta-llama/llama-3.1-8b-instruct`).

**To add Ollama** to the comparison: `brew install ollama`, `ollama serve`, `ollama pull llama3.2:1b` (or any model — set `OLLAMA_MODEL` in `.env` to match). If no Ollama server is reachable at `OLLAMA_HOST`, this leg is skipped automatically, not treated as an error.

## Expected output

```
Skipping OpenRouter: OPENROUTER_API_KEY not set (see .env.example).

Vibe-checking 2 model(s) across 3 prompt(s)

================================================================================
PROMPT: In one sentence, what is a sparse autoencoder used for?
================================================================================

[hf/Qwen/Qwen2.5-0.5B-Instruct]  (4.5s)
A sparse autoencoder is a type of neural network designed to learn compact representations from high-dimensional data while preserving the essential features.

[ollama/qwen2.5:0.5b]  (7.3s)
A sparse autoencoder is a type of neural network architecture designed to compress and encode data into a smaller, potentially lower-dimensional representation while retaining as much information as p
...
```

Which providers actually run — and the exact wording of each response — depends on what's configured and reachable on your machine; this is a real comparison, not a canned transcript.

## Expected runtime

- First run: 2–5 minutes (downloading the local HF model)
- Subsequent runs: well under 30 seconds for the local-only default; add a few seconds per extra provider

## Expected cost

$0 for the default local-only run. Adding OpenRouter costs a few cents at most for nine short completions (3 prompts × up to 3 providers). Adding Ollama costs nothing beyond the one-time model download.

## Done condition

`uv run main.py` prints per-prompt responses from every reachable provider and exits 0.

## Graduating to real research

This hello-world hardcodes 3 prompts and reads the output by eye. For real vibe-checking, see `ways-of-working/00-model-vibe-check.md`: widen the prompt set to cover the behaviors you actually care about, add more candidate models on each provider, and treat anything that looks promising or concerning enough to quantify as the trigger to move to `01-benchmark-execution` (a published benchmark) or `02-custom-evals` (a property no standard benchmark covers).

## Deliberate gaps at this scale

No scoring, no logging, no W&B, no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all templates. Scoring in particular is deliberately absent here, not just deferred: the moment you want a number instead of a read, that's Scenario 01 or 02, not this one.
