# 01 — Benchmark Execution (hello world)

Runs an 8-question MMLU-style benchmark against a model using Inspect, and prints a per-question score table. Toy scale, real result — this is here to prove the tool chain works, not to produce a research-grade capability estimate. See `ways-of-working/01-benchmark-execution.md` for the full scenario.

## Run it

```bash
uv sync
uv run main.py
```

No API key needed by default — it downloads a small local model (`Qwen/Qwen2.5-0.5B-Instruct`, ~1GB) via Inspect's `hf` provider on first run.

**To use OpenRouter instead** of a local model: copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and set `INSPECT_EVAL_MODEL=openrouter/<provider>/<model>` (e.g. `openrouter/meta-llama/llama-3.1-8b-instruct`).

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

The exact accuracy will vary run to run and model to model — this is a real eval against a real (if tiny) model, not a canned result.

## Expected runtime

- First run: 2–5 minutes (downloading the model)
- Subsequent runs: well under 1 minute

## Expected cost

$0 — the default local model needs no API key. If you switch to OpenRouter, expect a few cents at most for 8 short prompts against a small hosted model.

## Done condition

`uv run main.py` prints the per-question score table and an accuracy line, and exits 0.

## Graduating to real research

This hello-world hardcodes 8 questions and a 500M-parameter model. For real benchmark execution, see `ways-of-working/01-benchmark-execution.md`: swap in a full benchmark (MMLU, TruthfulQA, ARC) via Inspect's built-in task library, run across a real model set via OpenRouter, and log results to Weights & Biases.

## Deliberate gaps at this scale

No W&B logging and no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all seven templates.
