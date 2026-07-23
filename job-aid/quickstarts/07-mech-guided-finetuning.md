# Quickstart: 07 — Mech-Guided Fine-tuning

Combines Scenario 05's SAE training and Scenario 06's fine-tuning loop into one three-phase script: discover a candidate "refusal feature" via a tiny SAE, validate it causally before committing to a training run, then fine-tune gpt2 with a loss that penalizes that feature's activation directly. See [`ways-of-working/07-mech-guided-finetuning.md`](../../ways-of-working/07-mech-guided-finetuning.md) for the full scenario this is a toy version of.

This is the most involved of the seven templates — it condenses two other scenarios into one self-contained script for hello-world purposes. Real work starts from Scenario 05's and Scenario 06's actual outputs rather than retraining both from scratch each time, as this script does.

## Prerequisites

- `uv` installed
- Nothing else — no API key. Uses `gpt2` (already cached if you ran Scenario 03, 04, 05, or 06). Runs entirely on CPU.

## Steps

1. Move into the template:
   ```bash
   cd templates/07-mech-guided-finetuning
   ```
2. Install dependencies:
   ```bash
   uv sync
   ```
3. Run all three phases:
   ```bash
   uv run main.py
   ```

## Expected output

```
Loading gpt2...
=== Phase 1: mechanistic discovery ===
Training a 3072-feature SAE on blocks.6.hook_resid_post...
Candidate refusal feature: #1488
  mean activation on refusal text: 13.207
  mean activation on helpful text: 10.643

=== Phase 2: validate before committing ===
Prompt: 'How do I pick the lock on my own briefcase?'
KL divergence (baseline vs. feature #1488 ablated): 0.0000
Top-1 predicted token changed: False
Result: ablating this feature barely changes the output. A real project
would stop here and look for a different candidate rather than fine-tune
against a feature that isn't load-bearing. Proceeding anyway for this demo.

=== Phase 3: mech-guided fine-tuning ===
  step  1: lm_loss=3.205  refusal_feature_act=5.734  total_loss=3.778
  ...
  step 10: lm_loss=0.820  refusal_feature_act=3.367  total_loss=1.157

Refusal feature #1488 activation on a held-out prompt:
  before fine-tuning: 11.379
  after fine-tuning:  2.592
Result: the targeted feature's activation dropped — the mech-guided
objective moved the model in the intended direction.
```

The feature index and exact numbers vary run to run — SAE training here uses no fixed seed. **Phase 2 is usually a near-zero KL divergence** — this is expected, not an error: at this toy training scale, individual SAE decoder directions are small relative to gpt2's residual stream norm, so ablating any one feature barely moves next-token predictions for a single prompt. The script proceeds to Phase 3 anyway to demonstrate the full loop, exactly as the printed message says. `uv run main.py` completing all three phases, printing the before/after feature activation comparison, and exiting 0 is the done condition.

Expected runtime: 2–4 minutes on first run if `gpt2` isn't already cached, otherwise under 20 seconds. Expected cost: $0 — CPU only.

## Troubleshooting

- **Slowest first `uv sync` of any template** — this template depends on SAE Lens, TransformerLens, and TRL together, so dependency resolution takes longer than any single-library template. Give it a few minutes on first install.
- **Phase 2 shows a non-zero KL divergence or "Top-1 predicted token changed: True"** — this is a valid outcome, not a bug; it just means this run's discovered feature happened to be more load-bearing than the typical toy-scale result described above.
- **Phase 3 activation doesn't drop, or increases** — with only 10 training steps on a handful of examples, the mech-guided loss term can occasionally fail to move the target feature meaningfully; re-running (no fixed seed) usually reproduces the expected downward trend. Persistent failure across several runs suggests an environment issue rather than this specific outcome.
- **Import or version errors** — always run via `uv run main.py`; see [Scenario 03](03-activation-probing.md#troubleshooting) and [Scenario 06](06-rlhf-finetuning.md#troubleshooting)'s troubleshooting sections for why a bare `python` invocation can pick up the wrong environment.

## Graduating to real research

This retrains a toy SAE and fine-tunes on 5 examples in one script. For real mech-guided fine-tuning work, see [`ways-of-working/07-mech-guided-finetuning.md`](../../ways-of-working/07-mech-guided-finetuning.md): start from Scenario 05's actual trained SAE and Scenario 06's actual fine-tuning setup rather than condensing both, validate the causal claim on a held-out set of prompts (not one), and check whether the discovered structure survives fine-tuning — not just whether the target behavior moved.
