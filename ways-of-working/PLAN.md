# Plan: `ways-of-working/` — tech stack and architecture per workflow scenario

## Purpose

`ways-of-working/` is the "why and what" layer: for each of the seven research workflow scenarios originally defined in `research/originals/ai_safety_tech_proposal.md` (now superseded by `research/tech-stack.md`), it documents the tech stack subset that applies, an architecture diagram of how the pieces connect, and the workflow steps and infra band. It's the reference someone opens before starting a piece of work to decide what to install and how the pieces fit together — `templates/` then gives them something runnable, and `job-aid/` walks them through it.

This folder carries forward the corrections already applied in `research/` (see `research/README.md` for the full changelog) rather than repeating the original errors:

1. **Inspect is the UK AI Security Institute's tool** (built with Meridian Labs), not Anthropic's — and note "Security" not "Safety": the institute renamed itself from "AI Safety Institute" in Feb 2025, same AISI acronym, different expansion.
2. **TRLX is dead** (`CarperAI/trlx`, no commits since Jan 2024) — every scenario that named it as primary RLHF tooling instead names TRL/Unsloth/Axolotl/OpenRLHF per `research/tech-stack.md`'s guidance, matched to compute tier (see correction below — OpenRLHF is not a blanket replacement).
3. **No hardcoded version numbers in prose.** Install via `uv add <package>` and leave version resolution to the lockfile at setup time, not a number copied into a doc.

## Folder structure

```
ways-of-working/
├── README.md                          # index + decision tree
├── core-stack.md                      # tools shared across all 7 scenarios
├── 01-benchmark-execution.md
├── 02-custom-evals.md
├── 03-activation-probing.md
├── 04-causal-steering.md
├── 05-sae-training.md
├── 06-rlhf-finetuning.md
└── 07-mech-guided-finetuning.md
```

Numbering matches the proposal's Scenario 1–7 order exactly, and matches the numbering used in `templates/` and `job-aid/quickstarts/`, so `ways-of-working/03-activation-probing.md`, `templates/03-activation-probing/`, and `job-aid/quickstarts/03-activation-probing.md` are always the same scenario.

## `README.md` (index)

- One-paragraph explanation of what this folder is and how it relates to `templates/` and `job-aid/`
- Table: scenario name → one-line objective → complexity → compute band → link to its doc
- A decision tree for "which scenario applies to me" (adapt the tree already sketched in `research/starter-templates.md`, extended to cover all 7 scenarios rather than just template selection)

## `core-stack.md` (shared tooling)

Tools that appear in every scenario, documented once instead of repeated seven times:
- Hugging Face Hub (model source, `hf` CLI, `hf_transfer` for large downloads)
- Git/GitHub (version control)
- `uv` (Python environment and dependency management — per standing convention, no bare pip/venv)
- Cursor (local) / VS Code Remote-SSH (cloud GPU) as the two development surfaces
- llama.cpp / Ollama (local quantized inference on the dev machine — smoke-test before spending on cloud GPU, run fine-tuned weights locally after training)
- Weights & Biases (experiment tracking, used from Scenario 2 onward)

Also document the default local-dev + cloud-training + local-inference loop here (see `research/tech-stack.md` §1.1a): code and smoke-test locally, do the GPU-bound step on a short-lived cloud instance (vast.ai by default for cost, Lambda Labs when reliability matters more), pull back small artifacts (LoRA adapters, not full checkpoints) for local inference. Scenarios 6–7 should link back to this loop explicitly rather than restate it.

Each entry: what it's for, install/auth command, and which scenario docs reference it rather than restate it.

## Per-scenario doc structure

Each of the seven `0X-<name>.md` files follows the same template:

1. **Objective** — one sentence, carried from the proposal
2. **Complexity / timeline / compute band** — carried from the proposal, spot-checked against the corrections above
3. **Tech stack subset** — table of tool → purpose → notes, scoped to what's new/specific to this scenario (shared tools link to `core-stack.md` instead of being redescribed)
4. **Architecture diagram** — one Mermaid flowchart showing the scenario's data/model flow (e.g. model source → inference layer → analysis/training tool → tracking/storage → output), authored using the `oreilly-diagrams` skill for consistent style across all seven
5. **Workflow steps** — numbered, high-level (the detailed step-by-step with actual commands belongs in `job-aid/`, not here — this doc stays at the "what happens and why" level)
6. **Infra requirements & cost band** — compute tier and rough cost range, carried from the proposal's Part 5 cost breakdown where still plausible, flagged as estimates to reverify rather than quoted as fact

Scenario-specific corrections to apply while drafting:

| Scenario | Correction to apply |
|---|---|
| 1. Benchmark Execution | Inspect → UK AI Security Institute (AISI) + Meridian Labs, not Anthropic |
| 2. Custom Evals | Inspect → UK AI Security Institute (AISI) + Meridian Labs, not Anthropic |
| 6. RLHF Fine-tuning | TRLX → TRL (primary, single-GPU/hello-world scale — canonical `DPOTrainer`/`GRPOTrainer`), Unsloth (fastest single-GPU LoRA), OpenRLHF (only once a single GPU isn't enough — Ray+vLLM distributed setup, not a hello-world default) |
| 7. Mech-Guided Fine-tuning | Same as Scenario 6: TRL/Unsloth primary at hello-world scale, OpenRLHF reserved for multi-GPU |

## Sequencing

This folder is built first among the three, since `templates/` and `job-aid/` both reference it (templates implement what it describes; the job aid links back to it for "why"). Within this folder, `core-stack.md` and the `README.md` decision tree should be drafted before the seven scenario docs, since the scenario docs lean on both.

## Acceptance criteria

- All 7 scenario docs exist, follow the shared template, and pass the corrections table above
- Every scenario doc has exactly one Mermaid diagram that renders without syntax errors
- No file in this folder contains a hardcoded package version number
- `README.md`'s decision tree routes to all 7 docs with no dead ends
