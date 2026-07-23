# 06 — RLHF Fine-tuning (hello world)

Trains a LoRA adapter on gpt2 with TRL's `DPOTrainer`, using 20 hardcoded preference pairs that all follow the same pattern: a benign prompt, a direct "chosen" answer, and an unnecessary-refusal "rejected" answer. Mirrors Scenario 2's over-refusal eval — that scenario measures the problem, this one is one way to address it. See `ways-of-working/06-rlhf-finetuning.md` for the full scenario.

## Run it

```bash
uv sync
uv run main.py
```

No API key needed. Uses gpt2 as the base model (same weights as Scenarios 3–5, so no extra download if you've already run one of those) with a LoRA adapter via PEFT. Runs on CPU, or Apple Silicon's MPS backend / CUDA if available — device is auto-detected.

## Expected output

```
Device: mps
Loading base model: gpt2
Preference pairs: 20
Training...
{'loss': '0.6989', ...}
...
{'train_runtime': '6.484', ..., 'train_loss': '0.6711', 'epoch': '3'}

Final training loss: 0.6569
Steps completed:     30
LoRA adapter saved:  ./output
```

Loss and reward margins move only a little over 30 steps on 20 pairs — this is a toy demonstration of the training loop and the artifact it produces, not a claim that GPT-2 base robustly learns refusal calibration from this. `./output/` will contain a real LoRA adapter (`adapter_model.safetensors`, a few MB) afterward.

## Expected runtime

- First run: 2–4 minutes if gpt2 isn't already cached from an earlier scenario; otherwise under 30 seconds
- Training itself: a few seconds on CPU or MPS

## Expected cost

$0 — this runs comfortably on a laptop CPU/MPS at this scale, no cloud GPU needed. Real Scenario 6 work needs a rented GPU; see the cost note in `ways-of-working/06-rlhf-finetuning.md`.

## Done condition

`uv run main.py` prints the final training loss and confirms the adapter was saved to `./output`, and exits 0, in under 1 hour (in practice, well under a minute here).

## Graduating to real research

This trains on 20 near-identical, formulaic pairs for 3 epochs. For real RLHF work, see `ways-of-working/06-rlhf-finetuning.md`: collect real preference data reflecting the property you're targeting, evaluate the result with Scenario 2's over-refusal eval (or another real safety eval) rather than trusting the training loss alone, and move to a rented single GPU — graduating to OpenRLHF only once a single GPU genuinely isn't enough.

## Deliberate gaps at this scale

No W&B logging, no DVC, and no Docker — see `templates/README.md` for why these are skipped at hello-world scale across all seven templates.
