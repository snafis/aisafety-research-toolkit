# 04 — Causal Steering (hello world)

Tests one hypothesis with one ablation: does gpt2-small's layer-10 MLP causally matter for recalling "the Eiffel Tower is in the city of ___"? Zero-ablates that MLP's output and measures the drop in the logit for " Paris". See `ways-of-working/04-causal-steering.md` for the full scenario.

## Run it

```bash
uv sync
uv run main.py
```

No API key, no GPU — downloads gpt2-small (~550MB, cached by Hugging Face after the first run) and runs entirely on CPU.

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

## Expected runtime

- First run: 2–4 minutes (downloading gpt2-small, or instant if already cached from Scenario 03)
- Subsequent runs: a few seconds

## Expected cost

$0 — CPU only, no API calls.

## Done condition

`uv run main.py` prints the baseline/ablated logits, the effect size, and a one-line interpretation, and exits 0, in under 15 minutes.

## Graduating to real research

This tests exactly one hand-picked layer against one hand-picked prompt. For real causal-steering work, see `ways-of-working/04-causal-steering.md`: form the hypothesis from an actual finding (e.g. Scenario 3's probing results) rather than a known textbook fact, test on a held-out set of prompts rather than one example, and use nnsight when you need patching across larger models than fit comfortably in TransformerLens.

## Deliberate gaps at this scale

No W&B logging, no DVC, and no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all seven templates.
