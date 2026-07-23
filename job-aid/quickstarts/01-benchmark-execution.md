# Quickstart: 01 — Benchmark Execution

Runs an 8-question MMLU-style benchmark against a small local model using Inspect, and prints a per-question score table. See [`ways-of-working/01-benchmark-execution.md`](../../ways-of-working/01-benchmark-execution.md) for the full scenario this is a toy version of.

## Prerequisites

- `uv` installed (`curl -LsSf https://astral.sh/uv/install.sh | sh` — see [`ways-of-working/core-stack.md`](../../ways-of-working/core-stack.md))
- Nothing else. The default run downloads `Qwen/Qwen2.5-0.5B-Instruct` (~1GB, ungated) from Hugging Face Hub with no login required.
- Optional: an [OpenRouter](https://openrouter.ai/) API key, only if you want to run against a hosted model instead of the local one.

## Steps

1. Clone this repo and move into the template:
   ```bash
   cd templates/01-benchmark-execution
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Run the benchmark:
   ```bash
   uv run main.py
   ```
   This uses the local model by default — no key needed.

4. **Optional — run against OpenRouter instead:**
   ```bash
   cp .env.example .env
   # edit .env: set OPENROUTER_API_KEY, and set
   # INSPECT_EVAL_MODEL=openrouter/meta-llama/llama-3.1-8b-instruct (or another OpenRouter model)
   uv run main.py
   ```

## Expected output

```
Running 8-question benchmark against: hf/Qwen/Qwen2.5-0.5B-Instruct

Q#  Correct  Answer  Target  Question
--------------------------------------------------------------------------------
1   yes      B       B       What is the chemical symbol for gold?
2   yes      C       C       Which planet is known as the Red Planet?
...
--------------------------------------------------------------------------------
Accuracy: 87.5% (8 questions)
```

The exact accuracy will vary run to run — this is a real eval against a real model, not a canned result. `uv run main.py` exiting 0 with a printed score table is the done condition.

Expected runtime: 2–5 minutes on first run (model download), well under a minute afterward. Expected cost: $0 with the default local model.

## Troubleshooting

- **Stuck downloading the model / no progress for minutes** — check you can reach `huggingface.co` (corporate proxies and some VPNs block it). Once cached, `~/.cache/huggingface` is reused across scenarios 01–07 that share `Qwen2.5-0.5B-Instruct` or `gpt2`.
- **`ModuleNotFoundError` or a torch/transformers import error** — you likely ran `python main.py` instead of `uv run main.py`. `uv run` is what activates the template's own environment; a bare `python` uses whatever's on your system path.
- **Set `OPENROUTER_API_KEY` but it's still using the local model** — you also need to set `INSPECT_EVAL_MODEL` to an `openrouter/...` model string; the key alone doesn't switch providers. Also confirm you copied `.env.example` to `.env` (not just edited the example file — `python-dotenv` only reads `.env`).
- **401/402 from OpenRouter** — check the key is valid at [openrouter.ai/keys](https://openrouter.ai/keys) and that your account has credit; free-tier keys on some models are rate-limited.

## Graduating to real research

This hello-world hardcodes 8 questions and a 500M-parameter model. For real benchmark execution, see [`ways-of-working/01-benchmark-execution.md`](../../ways-of-working/01-benchmark-execution.md): swap in a full benchmark (MMLU, TruthfulQA, ARC) via Inspect's built-in task library, run across a real model set via OpenRouter, and log results to Weights & Biases.
