# 07 — Mech-Guided Fine-tuning (hello world)

Combines Scenario 5's SAE training and Scenario 6's fine-tuning loop into one three-phase script: discover a candidate "refusal feature" via a tiny SAE, validate it causally before committing to a training run, then fine-tune gpt2 with a loss that penalizes that feature's activation directly. See `ways-of-working/07-mech-guided-finetuning.md` for the full scenario.

This is the most involved of the seven templates — it condenses two other scenarios into one self-contained script for hello-world purposes. Real work should start from Scenario 5's and Scenario 6's actual outputs rather than retraining both from scratch each time, as this script does.

## Run it

```bash
uv sync
uv run main.py
```

No API key needed. Uses gpt2 (same weights as Scenarios 3–6). Runs entirely on CPU.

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

The specific feature index and numbers will vary run to run — SAE training here uses no fixed seed. **The Phase 2 result is usually a null result** (near-zero KL divergence): at this toy training scale, individual SAE decoder directions are small relative to gpt2's residual stream norm, so ablating any one feature barely moves the next-token distribution for a single prompt. The script proceeds to Phase 3 anyway to demonstrate the full loop; a real project would stop and look for a better candidate instead, exactly as the printed message says. That the fine-tuning loss (Phase 3) still visibly moves the feature's activation down, despite the weak Phase 2 ablation signal, is itself a real and slightly counterintuitive finding worth noticing — a static ablation and a training-time penalty are different interventions with different sensitivity.

## Expected runtime

- First run: 2–4 minutes if gpt2 isn't already cached from an earlier scenario; otherwise under 20 seconds

## Expected cost

$0 — CPU only.

## Done condition

`uv run main.py` runs all three phases to completion, prints the before/after feature activation comparison, and exits 0, in under 1 hour (in practice, well under a minute here).

## Graduating to real research

This retrains a toy SAE and fine-tunes on 5 examples in one script. For real mech-guided fine-tuning work, see `ways-of-working/07-mech-guided-finetuning.md`: start from Scenario 5's actual trained SAE and Scenario 6's actual fine-tuning setup rather than condensing both, validate the causal claim on a held-out set of prompts (not one), and check whether the discovered structure survives fine-tuning — not just whether the target behavior moved.

## Deliberate gaps at this scale

No W&B logging, no DVC, and no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all seven templates.
