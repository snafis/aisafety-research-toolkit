# aisafety-research-toolkit

A working reference for starting AI safety research without re-deriving the tool chain from scratch: which tool to reach for, why, and a runnable proof it works before you commit real compute to it.

## Why this exists

Every new research question in this space (evals, interpretability, fine-tuning) starts with the same unglamorous decision: which library, which model size, which GPU provider, how much will it cost. That decision is easy to get wrong in ways that only surface after hours of setup — a fine-tuning framework that's gone stale, a star count that doesn't reflect a repo's actual activity, a cloud bill for compute a laptop could have handled. This toolkit front-loads that decision-making once, so each new project starts from a validated stack rather than a fresh search.

It's organized around eight concrete research scenarios, from a five-minute model vibe-check to multi-GPU RLHF fine-tuning, each covered from three angles:

1. **What and why** — the tech stack for that scenario and how the pieces fit together
2. **Proof it works** — a minimal runnable example at toy scale
3. **How to run it yourself** — a step-by-step quickstart

## Start here

Don't know which scenario applies to you yet? The decision tree in [`ways-of-working/README.md`](ways-of-working/README.md#which-scenario-applies-to-me) routes by research question ("how does this model perform," "what is it representing internally," "I want to change its behavior") rather than by tool familiarity. If you don't have a question yet, either, start at Scenario 00 — it's built for exactly that.

## The eight scenarios

| # | Scenario | Objective | Compute band |
|---|---|---|---|
| 00 | Model Vibe-Check | Informally compare candidate models before deciding what to measure | None / API only |
| 01 | Benchmark Execution | Run existing benchmarks (MMLU, TruthfulQA, ARC) across open-weight models | None / API only |
| 02 | Custom Evals | Design custom safety evaluations no standard benchmark covers | API or small GPU |
| 03 | Activation Probing | Extract activations, train probes to detect safety-relevant features | GPU (CPU-viable at hello-world scale) |
| 04 | Causal Steering | Test the causal effect of intervening on a specific component | GPU, sustained |
| 05 | SAE Training | Decompose activations into interpretable features | GPU, sustained multi-day |
| 06 | RLHF Fine-tuning | Fine-tune with preference learning / RL for safety alignment | Single GPU to start; multi-GPU at scale |
| 07 | Mech-Guided Fine-tuning | Use mechanistic findings to shape a fine-tuning objective | Multi-GPU, sustained |

Full detail, including compute-band caveats and per-scenario architecture diagrams, lives in [`ways-of-working/`](ways-of-working/).

## Repo layout

Four top-level folders, each answering a different question, meant to be read in this order for a new scenario:

| Folder | Answers | Contents |
|---|---|---|
| [`ways-of-working/`](ways-of-working/) | What do I install, and how do the pieces fit? | Per-scenario tech stack, architecture diagrams, the decision tree, `core-stack.md` for the tools shared across all eight |
| [`templates/`](templates/) | Does it actually work? | One minimal runnable hello-world per scenario — toy models, toy data, real output, proves the tool chain before you spend real compute |
| [`job-aid/`](job-aid/) | How do I run it myself? | Step-by-step quickstarts that run the templates, plus a [tool-by-tool index](job-aid/README.md#tool-by-tool-index) if you just want one tool's setup steps without picking a scenario |
| [`research/`](research/) | Why this tool over the alternatives? | Background rationale, a [tooling directory](research/tooling-directory.md) of individual libraries by domain (with verified star counts and activity status), and a [starter-templates list](research/starter-templates.md) of full projects worth forking or studying |

`research/` is reference material and a point-in-time snapshot; if it ever conflicts with the other three, the other three win — they're the maintained, living docs.

## Index of tools covered

The full tool-by-tool index, each linked to the quickstart that first introduces it, is in [`job-aid/README.md`](job-aid/README.md#tool-by-tool-index). By category:

- **Inference & access:** Hugging Face Hub, Transformers, vLLM, llama.cpp / Ollama, OpenRouter
- **Evaluation:** Inspect, lighteval, lm-evaluation-harness
- **Interpretability:** TransformerLens, nnsight, nnterp, SAE Lens, Neuronpedia, scikit-learn
- **Fine-tuning:** TRL, Unsloth, OpenRLHF, PEFT, Accelerate, bitsandbytes
- **Config, tracking & versioning:** Hydra, Weights & Biases, DVC
- **Infrastructure:** Lambda Labs, RunPod, vast.ai, SkyPilot, Docker, uv, Git/GitHub, Cursor / VS Code Remote-SSH

## Conventions

- Every template and quickstart uses **uv** — no bare `pip`/`venv`.
- Templates run at the smallest viable scale (small open models, handfuls of examples) so a full run costs nothing and proves the tool chain, not the research result.
- Cost-consciousness is a first-class concern: the default workflow is local dev, short metered cloud sessions for the expensive step (training or sustained GPU work), and local inference on the result — see `ways-of-working/core-stack.md`.
