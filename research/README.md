# research/

Background research and tool rationale for this toolkit. This is reference material, not a runbook: it explains *why* a tool was chosen and what alternatives exist. For the operational side, use the other three top-level folders:

- **`ways-of-working/`** — the authoritative per-scenario tech stack and architecture diagrams (the "what/why" for each of the 7 workflow scenarios)
- **`templates/`** — minimal runnable hello-world examples, one per scenario
- **`job-aid/`** — step-by-step quickstarts that run the templates

If anything in `research/` conflicts with those three, the other three win — they're the maintained, living docs. This folder is a snapshot.

## Contents

| File | Covers |
|---|---|
| `tech-stack.md` | Tool layers (inference, eval, interp, fine-tuning, tracking, dev environment, infra), cost bands, success factors |
| `tooling-directory.md` | Individual libraries and repos by domain, with verified stars/status |
| `starter-templates.md` | Full project starters to fork (as opposed to individual libraries) |
| `originals/` | The three unedited source docs this folder was consolidated from |

## What changed from the original three docs

The original `ai_safety_tech_proposal.md`, `github_projects_and_templates.md`, and `starter_repos_templates.md` had a good tool selection but contained errors, caught in a review pass and fixed here rather than carried forward:

- **Inspect is the UK AI Security Institute's tool** (with Meridian Labs), not Anthropic's — corrected everywhere it was misattributed. Also note the institute renamed itself from "AI Safety Institute" in Feb 2025 (same AISI acronym).
- **TRLX (`CarperAI/trlx`) is inactive** since January 2024 and was demoted from "primary RLHF framework" to a historical footnote. Fine-tuning guidance now leads with **TRL** (Hugging Face, for RLHF/DPO), **Unsloth** (fastest for single-GPU LoRA), **Axolotl** (config-driven, team-friendly), and **OpenRLHF** (distributed, multi-GPU) — this was the specific "outdated options" fix requested when consolidating.
- **Hardcoded package version pins removed.** The original pinned e.g. `sae-lens==0.3.0` when the real current release was two major versions ahead. Every version claim here now points at "pin via `uv add` at setup time" instead of a number that goes stale within weeks.
- **Star counts and "Active" statuses re-verified** against the GitHub API rather than carried forward unchecked — a few were wrong (`cjackett/ai-safety` was listed at "500+" stars, actually low single digits) and two repos (`evals_template`, `interpretability-starter`) were relabeled from "Active" to "stale" based on their actual last-push dates.
- **Redundant scenario-mapping sections removed.** The original docs each had their own version of "which tool for which scenario" — that's now owned solely by `ways-of-working/`, so it isn't duplicated (and able to drift) across three places.
- **`RunwayML` corrected to a GPU-rental context** (the original listed it alongside Lambda Labs as a GPU provider; Runway is a generative-video company, not compute infrastructure).
- **Local inference added**: llama.cpp and Ollama, for running quantized models on a laptop (Metal on Mac) without any cloud dependency — smoke-testing before spending on GPU time, and running fine-tuned weights locally after training.
- **vast.ai added** as a third GPU-rental option alongside Lambda Labs and RunPod, generally the cheapest of the three, and documented a default **local dev → short cloud training run → local inference** loop (`tech-stack.md` §1.1a) for cost-conscious fine-tuning work — code and iterate on a Mac, rent a GPU only for the training step, pull back a small LoRA adapter rather than a full checkpoint, run the result locally.

The originals are kept unedited in `originals/` for audit purposes, not because they're still authoritative.
