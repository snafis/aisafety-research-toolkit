# Plan: `templates/` — hello-world repos per workflow scenario

## Purpose

`templates/` is the "working code" layer: one minimal, cheap, runnable example per scenario that exercises the primary tool(s) from the matching `ways-of-working/` doc end to end, at toy scale. The point isn't to demonstrate research-grade results — it's to prove the tool chain works on your machine/account before you invest real compute in it. `job-aid/` then walks a first-time user through actually running each one.

## Folder structure

```
templates/
├── README.md                              # index, shared conventions
├── 01-benchmark-execution/
├── 02-custom-evals/
├── 03-activation-probing/
├── 04-causal-steering/
├── 05-sae-training/
├── 06-rlhf-finetuning/
└── 07-mech-guided-finetuning/
```

All templates live as subfolders in this one repo (confirmed with the user — not separate GitHub repos), numbered to match `ways-of-working/` and `job-aid/quickstarts/`.

## Shared conventions (documented once in `templates/README.md`)

- **`uv`-managed**: every template subfolder has its own `pyproject.toml`; setup is always `uv sync` then `uv run <script>`. No bare `pip`/`venv` anywhere.
- **`README.md` per template**: purpose, exact command to run, expected output, expected runtime, expected cost (most should be $0 / CPU-only; flag the ones that genuinely need a GPU).
- **`.env.example`** where API keys are needed (e.g. HF token, OpenRouter key), never a committed `.env`.
- **No W&B/Docker at hello-world scale.** The full stack in `ways-of-working/` includes experiment tracking and containerization; the hello-world versions skip both to keep the barrier to entry low. Each template's README notes this explicitly so it's clear the gap is deliberate, not an oversight.
- **Deliberately tiny by design**: smallest viable open model, smallest viable dataset (often a handful of hardcoded prompts), lowest hyperparameter counts that still produce a meaningful (if not good) result.

## Scaffold table (to fill in during drafting)

| # | Scenario | Minimal model | Minimal task/data | Primary library | Compute tier | Target runtime |
|---|---|---|---|---|---|---|
| 01 | Benchmark Execution | small open model via OpenRouter or local | 5–10 MMLU-style questions | Inspect | CPU / API only | < 5 min |
| 02 | Custom Evals | same as 01 | 5 hardcoded prompts + 1 custom scorer | Inspect | CPU / API only | < 5 min |
| 03 | Activation Probing | `gpt2-small` | ~20 labeled prompts | TransformerLens + scikit-learn | CPU | < 10 min |
| 04 | Causal Steering | `gpt2-small` | 1 hypothesis, 1 ablation | TransformerLens or nnsight | CPU or small GPU | < 15 min |
| 05 | SAE Training | `gpt2-small`, 1 layer | tiny activation slice, few epochs | SAE Lens | Single consumer GPU | < 30 min |
| 06 | RLHF Fine-tuning | smallest viable causal LM (e.g. a distilled/small model) | tiny preference set (~20 pairs) | `trl` (`DPOTrainer`) | Single GPU | < 1 hr |
| 07 | Mech-Guided Fine-tuning | same base as 05/06 | reuses Scenario 05's SAE + Scenario 06's tiny FT loop | SAE Lens + `trl` | Single GPU | < 1 hr |

For Scenarios 5–7, follow the local-dev + cloud-training + local-inference loop from `research/tech-stack.md` §1.1a: rent the GPU on vast.ai (cheapest default) or Lambda Labs (if reliability matters more) only for the training step, produce a small artifact (LoRA adapter, not a full checkpoint), and verify the result locally via llama.cpp/Ollama once it's pulled back down. Each of those templates' README should state the expected vast.ai/Lambda cost for that specific run, not just the compute tier.

Exact model/dataset choices get finalized when each template is actually built — this table is the planning-time hypothesis, not a locked spec. Scenarios 6–7 are the ones most likely to need revisiting once real compute costs are checked.

## Reuse over reinvention

Rather than building every template from a blank file, base each on a pattern already surfaced in the earlier review:

- **Scenarios 1–2 (eval-heavy)**: borrow the caching + config-override pattern from `jplhughes/evals_template` (Hydra-based, `++` CLI overrides) as a style reference, even though that upstream repo itself is stale — the pattern is still sound.
- **Scenarios 3–4 (interp)**: borrow the hook-registration style from the ARENA TransformerLens tutorials (`callummcdougall/ARENA_3.0`), trimmed to the minimum needed for a hello-world.
- **Scenario 5 (SAE)**: borrow structure from SAE Lens's own tutorial notebook rather than inventing a training loop from scratch.
- **Scenarios 6–7 (fine-tuning)**: borrow from `trl`'s own DPO example script — it's the canonical single-GPU implementation and matches TRL as primary at hello-world scale in `ways-of-working/06-rlhf-finetuning.md`. Don't reach for OpenRLHF's quickstart here: it assumes a Ray+vLLM distributed setup that's disproportionate to a 20-pair, single-GPU demo.

These are references to adapt, not verbatim copies — license and attribution get checked per-template when the code is actually written.

## Acceptance criteria per template

Each template's README states a single unambiguous "done" condition, e.g.:
- 01: "`uv run main.py` prints a per-question score table and exits 0."
- 03: "`uv run main.py` prints probe accuracy and exits 0 in under 10 minutes on CPU."
- 05: "`uv run main.py` prints final reconstruction loss and exits 0 in under 30 minutes on a single GPU."

A template isn't "done" until someone other than its author can clone the repo, run the stated command with no prior context beyond the README, and get the stated output.

## Sequencing

Build after `ways-of-working/` (each template implements what that folder's matching doc describes) and before `job-aid/` (the job aid's steps assume these templates exist and are runnable). Within this folder, build roughly in scenario order — 1–2 are cheapest and validate the overall template conventions before the costlier GPU-bound scenarios (5–7) are attempted.
