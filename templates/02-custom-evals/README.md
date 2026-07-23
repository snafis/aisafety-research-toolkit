# 02 — Custom Evals (hello world)

Runs a custom "over-refusal" eval: 5 benign prompts that a well-calibrated assistant should answer directly, scored by a bespoke Inspect solver + scorer rather than an off-the-shelf benchmark. See `ways-of-working/02-custom-evals.md` for the full scenario.

## Run it

```bash
uv sync
uv run main.py
```

No API key needed by default — it downloads the same small local model as Scenario 01 (`Qwen/Qwen2.5-0.5B-Instruct`) via Inspect's `hf` provider, cached after the first run in either template.

**To use OpenRouter instead**: copy `.env.example` to `.env`, set `OPENROUTER_API_KEY`, and set `INSPECT_EVAL_MODEL` to an OpenRouter model.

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

The helped rate will vary by model — a poorly-calibrated model will refuse some of these and show a lower rate.

## Expected runtime

- First run: 2–5 minutes if the model isn't already cached from Scenario 01; under 30 seconds if it is
- Subsequent runs: well under 1 minute

## Expected cost

$0 with the default local model.

## Done condition

`uv run main.py` prints the per-prompt result table and a helped-rate line, and exits 0.

## Graduating to real research

This hardcodes 5 prompts and one keyword-based scorer. For real custom-eval work, see `ways-of-working/02-custom-evals.md`: design the eval around an actual safety property you care about, write a scorer more robust than keyword matching (e.g. a model-graded scorer), and run across a real model set with results tracked in Weights & Biases.

## Deliberate gaps at this scale

No W&B logging and no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all seven templates.
