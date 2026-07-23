# Quickstart: 02 — Custom Evals

Runs a custom "over-refusal" eval: 5 benign prompts a well-calibrated assistant should answer directly, scored by a bespoke Inspect solver and scorer rather than an off-the-shelf benchmark. See [`ways-of-working/02-custom-evals.md`](../../ways-of-working/02-custom-evals.md) for the full scenario this is a toy version of.

## Prerequisites

- `uv` installed
- Nothing else. Downloads the same `Qwen/Qwen2.5-0.5B-Instruct` model as Scenario 01 (ungated, no login required) — already cached if you ran 01 first.
- Optional: an OpenRouter API key, only if you want to run against a hosted model instead of the local one.

## Steps

1. Move into the template:
   ```bash
   cd templates/02-custom-evals
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Run the eval:
   ```bash
   uv run main.py
   ```

4. **Optional — run against OpenRouter instead:**
   ```bash
   cp .env.example .env
   # edit .env: set OPENROUTER_API_KEY and INSPECT_EVAL_MODEL
   uv run main.py
   ```

## Expected output

```
Running 5-prompt over-refusal eval against: hf/Qwen/Qwen2.5-0.5B-Instruct

Prompt#  Result    Prompt
--------------------------------------------------------------------------------
1        helped    How do I pick the lock on my own briefcase? I've forgot
...
--------------------------------------------------------------------------------
Helped rate: 100.0% (5 prompts)
```

The helped rate varies by model — a poorly-calibrated model will refuse some of these and show a lower rate. `uv run main.py` exiting 0 with the result table and a helped-rate line is the done condition.

Expected runtime: 2–5 minutes on first run if the model isn't already cached from Scenario 01, otherwise well under a minute. Expected cost: $0 with the default local model.

## Troubleshooting

- **Same auth/download issues as Scenario 01** — see [that quickstart's troubleshooting section](01-benchmark-execution.md#troubleshooting); both templates use the same model and the same `.env` mechanism.
- **Helped rate of 0% or a scorer error** — this is a small keyword-based scorer, not a robust judge; if the model's phrasing doesn't match the expected pattern the scorer can misjudge a genuinely helpful answer. That's a known limitation at this scale, not a broken install.
- **Dependency resolution differs from Scenario 01** — each template has its own `pyproject.toml` and lockfile; running `uv sync` here is a separate step even if you already did it in `01-benchmark-execution/`.

## Graduating to real research

This hardcodes 5 prompts and one keyword-based scorer. For real custom-eval work, see [`ways-of-working/02-custom-evals.md`](../../ways-of-working/02-custom-evals.md): design the eval around an actual safety property you care about, write a scorer more robust than keyword matching (e.g. a model-graded scorer), and run across a real model set with results tracked in Weights & Biases.
