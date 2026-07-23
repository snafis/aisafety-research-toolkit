# Quickstart: 00 — Model Vibe-Check

Sends three prompts to whichever models are actually reachable — a local Hugging Face model, a hosted model via OpenRouter, a local quantized model via Ollama — and prints the responses side by side. See [`ways-of-working/00-model-vibe-check.md`](../../ways-of-working/00-model-vibe-check.md) for the full scenario this is a toy version of.

## Prerequisites

- `uv` installed (`curl -LsSf https://astral.sh/uv/install.sh | sh` — see [`ways-of-working/core-stack.md`](../../ways-of-working/core-stack.md))
- Nothing else. The default run downloads `Qwen/Qwen2.5-0.5B-Instruct` (~1GB, ungated, shared with quickstarts 01–02) from Hugging Face Hub with no login required.
- Optional: an [OpenRouter](https://openrouter.ai/) API key, to add a hosted model to the comparison.
- Optional: [Ollama](https://ollama.com/) installed and running (`brew install ollama`), to add a local quantized model to the comparison.

## Steps

1. Clone this repo and move into the template:
   ```bash
   cd templates/00-model-vibe-check
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Run the vibe-check:
   ```bash
   uv run main.py
   ```
   This vibe-checks the local model alone by default — no key or extra server needed.

4. **Optional — add OpenRouter to the comparison:**
   ```bash
   cp .env.example .env
   # edit .env: set OPENROUTER_API_KEY (OPENROUTER_MODEL defaults to
   # meta-llama/llama-3.1-8b-instruct — override it if you want a different one)
   uv run main.py
   ```

5. **Optional — add Ollama to the comparison:**
   ```bash
   ollama serve &            # start the local server, if it isn't already running
   ollama pull llama3.2:1b   # or any model — set OLLAMA_MODEL in .env to match
   uv run main.py
   ```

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

A skipped provider prints one note and moves on rather than failing the run — this is expected, not an error. `uv run main.py` printing per-prompt responses from every reachable provider and exiting 0 is the done condition.

Expected runtime: 2–5 minutes on first run (model download), well under 30 seconds afterward for the local-only default. Expected cost: $0 with the default local-only run.

## Troubleshooting

- **Stuck downloading the model / no progress for minutes** — check you can reach `huggingface.co` (corporate proxies and some VPNs block it). Once cached, `~/.cache/huggingface` is reused across quickstarts 00–07 that share `Qwen2.5-0.5B-Instruct` or `gpt2`.
- **`ModuleNotFoundError` or a torch/transformers import error** — you likely ran `python main.py` instead of `uv run main.py`. `uv run` activates the template's own environment; a bare `python` uses whatever's on your system path.
- **Set `OPENROUTER_API_KEY` but OpenRouter is still skipped** — confirm you copied `.env.example` to `.env` (not just edited the example file — `python-dotenv` only reads `.env`).
- **Ollama always skipped even though `ollama serve` is running** — the template checks `OLLAMA_HOST` (default `http://localhost:11434`); confirm nothing else is bound to that port and that `ollama list` shows the model you expect.
- **401/402 from OpenRouter** — check the key is valid at [openrouter.ai/keys](https://openrouter.ai/keys) and that your account has credit.

## Graduating to real research

This hello-world hardcodes 3 prompts and reads the output by eye. For real vibe-checking, see [`ways-of-working/00-model-vibe-check.md`](../../ways-of-working/00-model-vibe-check.md): widen the prompt set to cover the behaviors you actually care about, add more candidate models per provider, and treat anything promising or concerning enough to quantify as the trigger to move to `01-benchmark-execution` or `02-custom-evals`.
