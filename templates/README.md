# templates/

The "working code" layer: one minimal, runnable example per scenario that exercises the primary tool(s) from the matching `ways-of-working/` doc end to end, at toy scale. The point isn't research-grade results — it's proving the tool chain works on your machine before you invest real compute in it. `job-aid/` then walks a first-time user through actually running each one.

All eight templates live as subfolders in this repo, numbered to match `ways-of-working/` and `job-aid/quickstarts/`.

## Shared conventions

- **`uv`-managed.** Every template has its own `pyproject.toml`. Setup is always:
  ```bash
  cd 0X-<name>/
  uv sync
  uv run main.py
  ```
  No bare `pip`/`venv` anywhere.
- **A `README.md` per template**, each with: purpose, exact command, expected output (a real excerpt, not a mockup), expected runtime, expected cost, and a single unambiguous "done" condition.
- **`.env.example` where an API key is optional** (Scenarios 0–2, for OpenRouter) — never a committed `.env`. Scenarios 3–7 need no keys at all.
- **No W&B and no Docker at hello-world scale.** The full stack in `ways-of-working/` includes experiment tracking and containerization; these templates skip both to keep the barrier to entry at "clone and run." Every template README says so explicitly, so the gap reads as deliberate, not an oversight.
- **Deliberately tiny by design:** the smallest viable open model, the smallest viable dataset (often a handful of hardcoded prompts), the lowest hyperparameter counts that still produce a real, if not good, result.
- **Shared model weights where possible.** Scenarios 0–2 all use `Qwen/Qwen2.5-0.5B-Instruct`; Scenarios 3–7 all use `gpt2`. Downloading each once (in whichever of its scenarios you run first) covers the rest of that group — no template needs a distinct new model.

## Scaffold table (as built)

| # | Scenario | Model | Task / data | Primary library | Compute | Actual runtime |
|---|---|---|---|---|---|---|
| 00 | Model Vibe-Check | `Qwen/Qwen2.5-0.5B-Instruct` (local, no key) + optional OpenRouter + optional Ollama | 3 prompts, no scoring | `transformers` + direct HTTP calls | CPU | ~20s once cached, local-only |
| 01 | Benchmark Execution | `Qwen/Qwen2.5-0.5B-Instruct` (local, no key) | 8 MMLU-style questions | Inspect | CPU | ~10s once cached |
| 02 | Custom Evals | same as 01 | 5 prompts, custom over-refusal scorer | Inspect | CPU | ~15s once cached |
| 03 | Activation Probing | `gpt2` | 20 labeled sentiment prompts | TransformerLens + scikit-learn | CPU | ~10s once cached |
| 04 | Causal Steering | `gpt2` | 1 hypothesis, 1 MLP ablation | TransformerLens | CPU | a few seconds |
| 05 | SAE Training | `gpt2`, 1 layer | 40-sentence corpus, 32,768 tokens | SAE Lens | CPU | ~12s |
| 06 | RLHF Fine-tuning | `gpt2` + LoRA | 20 preference pairs | TRL (`DPOTrainer`) | CPU / MPS | ~2s training |
| 07 | Mech-Guided Fine-tuning | `gpt2` | reuses 05's SAE approach + 06's FT loop | SAE Lens + TRL | CPU | ~13s |

All eight were run end to end while building this folder; the runtimes above are real, not estimates. First-run time for any of them is dominated by the one-time `gpt2` or `Qwen2.5-0.5B` download (2–4 minutes on a typical connection), not by compute.

Note the divergence from the original planning-time hypothesis in `PLAN.md`: Scenarios 1–2 originally proposed "small open model via OpenRouter or local" as an open choice — built as local-by-default (Inspect's `hf` provider, zero API key) with OpenRouter as a documented opt-in, so the templates run with no signup required. Scenarios 6–7 originally scaffolded OpenRHLF as a possible primary library; built with TRL instead, per the correction in `ways-of-working/PLAN.md` (OpenRLHF's Ray/vLLM distributed setup is disproportionate to a single-GPU hello-world).

## Reuse over reinvention — what was actually used

- **Scenario 00 (Model Vibe-Check):** no eval framework — direct calls per provider (a `transformers` `pipeline()` for local HF, a raw REST call to OpenRouter's chat completions endpoint, a raw REST call to Ollama's `/api/chat`) since there's nothing to score, only responses to read side by side. Deliberately lighter-weight than the Inspect task/solver/scorer machinery used from Scenario 01 onward.
- **Scenarios 1–2 (eval-heavy):** built directly on Inspect's own `Task`/`Sample`/`Solver`/`Scorer` primitives (`multiple_choice()` + `choice()` for 1, a custom `@solver`/`@scorer` pair for 2) rather than an external template — Inspect's current API (v0.3.x) is expressive enough on its own that the `evals_template` Hydra pattern mentioned in the original plan wasn't needed for a hello-world this small.
- **Scenarios 3–4 (interp):** TransformerLens's own `run_with_cache`/`run_with_hooks` pattern, in the same style as the ARENA tutorials — hook a named activation, read or replace it.
- **Scenario 5 (SAE):** SAE Lens's `LanguageModelSAETrainingRunner` + `StandardTrainingSAEConfig`, with an `override_dataset` (a 40-sentence in-memory corpus) and `override_model` (a pre-loaded `HookedTransformer`) instead of streaming a large public dataset — keeps the template dependency-light and fast without changing the training API surface real work would use.
- **Scenarios 6–7 (fine-tuning):** TRL's `DPOTrainer` with a `peft.LoraConfig`, following TRL's own DPO example structure. Scenario 7 layers a hand-written loss term (LM loss + a penalty on one SAE feature's activation) on top of a manual training loop rather than subclassing `DPOTrainer` — more transparent for a hello-world, and avoids depending on TRL-internal methods that change between versions.

## Acceptance criteria per template

Each template's README states one unambiguous "done" condition, confirmed by actually running it, e.g.:
- 00: `uv run main.py` prints per-prompt responses from every reachable provider and exits 0.
- 01: `uv run main.py` prints a per-question score table and exits 0.
- 03: `uv run main.py` prints probe accuracy and exits 0, in under 10 minutes on CPU.
- 05: `uv run main.py` prints final reconstruction metrics and exits 0, in under 30 minutes on a single GPU.

A template isn't "done" until someone other than its author can clone the repo, run the stated command with no prior context beyond the README, and get the stated output — every template here was run fresh, in a clean `uv` environment, to confirm exactly that.

## Sequencing

Built after `ways-of-working/` (each template implements what that folder's matching doc describes) and before `job-aid/` (the job aid's steps assume these templates exist and are runnable).
