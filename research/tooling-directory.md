# GitHub Projects & Tooling Directory

Curated, spot-checked catalog of open-source tooling for AI safety research, organized by domain. Every repo below was verified against the GitHub API on 2026-07-22 (stars, last-push date, archived status) — figures are current as of that check, not aspirational, with one exception: SkyPilot was added and verified 2026-07-23. For which tool to use in which workflow, see `ways-of-working/`; for a runnable example, see `templates/`.

---

## Evaluation Frameworks & Benchmarks

### Inspect AI (official)
**Repository:** https://github.com/UKGovernmentBEIS/inspect_ai
**Stars:** ~2,400 · **License:** MIT · **Status:** Active (maintained by the **UK AI Safety Institute**)

Official framework for LLM evaluations with built-in support for tool use, multi-turn dialogue, and model-graded scoring. Composable building blocks (datasets, solvers, scorers), Python-first (no config DSL), multi-model support.

```bash
uv add inspect-ai
# docs: https://inspect.aisi.org.uk/docs
```

### Inspect Evals Collection
**Repository:** https://github.com/UKGovernmentBEIS/inspect_evals · **Status:** Active

Official collection of ready-to-run evaluations built on Inspect, plus an eval-implementation template. Includes safety evals (refusal, content-policy adherence) and capability evals (coding, reasoning, MMLU-style).

### lighteval (Hugging Face)
**Repository:** https://github.com/huggingface/lighteval
**Stars:** ~2,500 · **Status:** Active

What most public leaderboards run under the hood. Reach for this when you need to reproduce a published benchmark score exactly rather than run a custom safety eval.

### lm-evaluation-harness (EleutherAI)
**Repository:** https://github.com/EleutherAI/lm-evaluation-harness
**Stars:** ~13,400 · **Status:** Active

Older and less ergonomic for custom safety tasks than Inspect, but still the widest-coverage standardized benchmark suite and a common reference implementation.

### Safety-specific benchmark suites

- **SafetyBench** (https://github.com/thu-coai/SafetyBench) — 11,435 multiple-choice questions across 7 safety categories, English & Chinese, ACL 2024. ~300 stars, active.
- **AILuminate** (https://github.com/mlcommons/ailuminate) — MLCommons AI Risk & Reliability benchmark, 24,000 human-generated prompts across 12 hazard categories. Membership required for full access: https://www.ailuminate.org.
- **safety-eval / WildGuard** (Allen AI, https://github.com/allenai/safety-eval) — 14+ safety benchmarks in one framework, including MT-Bench, AlpacaEval2, BBQ, StrongReject, WMDP.

### Curated lists

- **awesome-ai-eval** (https://github.com/Vvkmnn/awesome-ai-eval) — links to DeepEval, ColossalEval, lighteval, OpenAI Evals, lmms-eval, and more.

---

## Mechanistic Interpretability Tools

### TransformerLens (official)
**Repository:** https://github.com/TransformerLensOrg/TransformerLens
**Stars:** ~3,700 · **License:** MIT · **Status:** Active

De facto standard library for mechanistic interpretability of GPT-style models. Hooks on every layer, activation caching/manipulation, support for 100+ open-weight models, built-in logit lens.

```bash
uv add transformer-lens
```

**Learning resources:**
- ARENA Mechanistic Interp Tutorials (https://github.com/callummcdougall/ARENA_3.0) — practical exercises: induction head discovery, IOI circuit replication, full notebooks with solutions.

### nnsight
**Repository:** https://github.com/ndif-team/nnsight
**Stars:** ~1,000 · **License:** MIT · **Status:** Active (Northeastern University NDIF team)

Pythonic context-manager API for interpreting and intervening on model internals. HuggingFace-compatible, supports remote execution on larger models via NDIF infrastructure, gradient computation w.r.t. intermediate values.

### nnterp
**Repository:** https://github.com/ndif-team/nnterp *(moved from `Butanium/nnterp`, old URL redirects)*
**Status:** Active

Lightweight wrapper around nnsight providing a unified interface across 50+ model variants. Write intervention code once, run it across Llama/Mistral/Qwen/etc.

---

## Sparse Autoencoders & Feature Analysis

### SAE Lens (official)
**Repository:** https://github.com/decoderesearch/SAELens
**Stars:** ~1,500 · **License:** MIT · **Status:** Active

Training and analyzing SAEs for mechanistic interpretability. Ships with a registry of pre-trained SAEs for major model families (Gemma Scope, Llama, Qwen) — check the registry before training your own.

```bash
uv add sae-lens
```

```python
from sae_lens import SAE
sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_12/width_16k/canonical",
    device="cuda",
)
```

### sae_vis
**Repository:** https://github.com/callummcdougall/sae_vis

Feature-centric and prompt-centric SAE visualizations.

### Neuronpedia (optional, hosted)
**Repository:** https://github.com/hijohnnylin/neuronpedia
**Stars:** ~1,100 · **Status:** Active

Public dashboard for browsing pre-trained SAE features without running anything locally. Good for orientation before committing compute to your own SAE run.

### Alternative SAE training libraries

- **Sparsify** (https://github.com/EleutherAI/sparsify) — lean TopK-activation SAE training, no disk caching, good for very large models.
- **dictionary-learning** (https://github.com/noanabeshima/dictionary-learning) — hackable, research-friendly, less opinionated than SAE Lens.
- **OpenAI Sparse Autoencoders** (https://github.com/openai/sparse_autoencoder) — official OpenAI reference implementation with a trained-SAE viewer.

---

## Local Inference & Cloud GPU Marketplaces

### llama.cpp
**Repository:** https://github.com/ggml-org/llama.cpp
**Stars:** ~121,000 · **Status:** Active

CPU/Metal/CUDA inference for quantized (GGUF) models. On a Mac, the Metal backend makes this the standard way to run a model locally with no cloud dependency — useful for smoke-testing a pipeline before spending on GPU time, or for running a fine-tuned model after training.

### Ollama
**Repository:** https://github.com/ollama/ollama
**Stars:** ~176,000 · **Status:** Active

Wraps llama.cpp with a `pull`/`run` CLI and an OpenAI-compatible local server. Lower friction than llama.cpp directly — reach for this first, drop to raw llama.cpp if you need more control over quantization or build flags.

### vast.ai
**CLI repository:** https://github.com/vast-ai/vast-cli
**Stars:** ~200 · **Status:** Active

Spot-priced GPU marketplace, generally the cheapest on-demand option of the three covered here (vast.ai, RunPod, Lambda Labs — see `tech-stack.md` §1.7), at the cost of more variable availability and less consistent hardware than a dedicated provider. Good default for short, cheap training runs where price matters more than guaranteed uptime.

### SkyPilot
**Repository:** https://github.com/skypilot-org/skypilot
**Stars:** ~10,500 · **License:** Apache-2.0 · **Status:** Active

Multi-cloud GPU orchestration: one YAML task describes hardware, setup, and run commands; SkyPilot picks a provider, provisions, syncs your code, streams logs back, and tears the instance down when finished. Sits on top of the providers already listed above rather than replacing them — supports vast.ai, RunPod, and Lambda Cloud alongside the major clouds. Vast is specifically a "community"-maintained backend per SkyPilot's own docs (thinner support than the first-party clouds, still officially documented and installable). Optional: automates the manual SSH loop described in `ways-of-working/core-stack.md`, worth it once iterating on cloud training often enough (Scenarios 05–07) that the manual cycle adds friction. For a worked example wiring this together with Hydra-style configs and W&B, see `research/starter-templates.md`.

```bash
uv add "skypilot[vast]"   # or [runpod], [lambda] — install the extra(s) for your provider(s)
```

---

## Fine-Tuning Infrastructure

Recommendation update: TRLX (`CarperAI/trlx`) had no commits since January 2024 as of this check and should not be used for new work. It's listed here only for historical context.

### TRL (Hugging Face)
**Repository:** https://github.com/huggingface/trl
**Stars:** ~18,900 · **Status:** Active

SFT, DPO, PPO, GRPO. The default choice for preference-tuning and RLHF now that TRLX is inactive.

### Unsloth
**Repository:** https://github.com/unslothai/unsloth
**Stars:** ~68,700 · **Status:** Active

Fast LoRA/QLoRA fine-tuning, single-GPU focused. The most widely adopted efficiency-focused fine-tuning library — good default for hello-world-scale and budget-constrained work.

### Axolotl
**Repository:** https://github.com/axolotl-ai-cloud/axolotl
**Stars:** ~12,200 · **Status:** Active

Config-driven (YAML) multi-method fine-tuning. Good fit when you want reproducible, declarative configs across many experiment variants rather than hand-written training scripts.

### OpenRLHF
**Repository:** https://github.com/OpenRLHF/OpenRLHF
**Stars:** ~9,800 · **License:** Apache 2.0 · **Status:** Active

Ray + vLLM based distributed RLHF. Auto tensor/pipeline parallelism, DeepSpeed ZeRO-3, supports PPO, REINFORCE++, GRPO, RLOO. Reach for this once a single GPU isn't enough.

### trlX (historical, not recommended)
**Repository:** https://github.com/CarperAI/trlx — inactive since January 2024. Kept here as a citation for older papers/case studies referencing it, not as a current recommendation.

---

## Red-Teaming & Adversarial Evaluation

### cjackett/ai-safety
**Repository:** https://github.com/cjackett/ai-safety
**Stars:** low single digits · **Status:** Active

Note on framing: this is one person's solo portfolio project (created Dec 2025), not an established community reference — an earlier pass at this catalog overstated its star count. That said, the content itself checks out: 12 structured hands-on experiments (behavioral alignment testing, jailbreak evaluation across 4 attack types, multimodal safety, induction-head analysis with TransformerLens) with real, verifiable results in the README. Worth reading for a worked example of an integrated eval + interp workflow, not for its popularity.

### Other red-teaming resources

- **AI-Red-Teaming-Guide** (https://github.com/requie/AI-Red-Teaming-Guide) — ~640 stars, active. Guide to adversarial testing methodology, agent-based red-teaming, EU AI Act Article 15 context.
- **Awesome-LLM-Red-Teaming** (https://github.com/user1342/Awesome-LLM-Red-Teaming) — curated list of red-teaming tools and training resources (Folly, DamnVulnerable*LLM, RedTeam Arena).
- **OpenRedTeaming** (https://github.com/Libr-AI/OpenRedTeaming) — curated collection of 70+ red-teaming papers and defenses.
- **llm-red-teaming-dataset** (https://github.com/NaviRocker/llm-red-teaming-dataset) — small (~8 stars), 8+ categories of red-teaming prompts; useful as a seed dataset, not a maintained framework.

---

## Project Templates & Reproducibility Infrastructure

### cookiecutter-ml-research
**Repository:** https://github.com/csinva/cookiecutter-ml-research · **Status:** Active

Structured project template for ML research experiments: `src/`, `experiments/`, `scripts/`, `notebooks/`. Uses `uv run` in its examples.

### cookiecutter-reproducible-research
**Repository:** https://github.com/timtroendle/cookiecutter-reproducible-research

Snakemake + Pandoc based, full workflow automation with HTML/PDF report generation, cluster variant available for HPC.

### savethat
**Repository:** https://github.com/berleon/savethat

Lightweight wrapper for saving/organizing ML experiments, aimed at limited-budget solo researchers (PhD-student use case).

---

## Integrated Safety Frameworks

- **AISafetyLab** (https://github.com/thu-coai/AISafetyLab) — unified attack/defense/evaluation framework, active as of this check.
- **Mechanistic Interpretability GitHub topic** (https://github.com/topics/mechanistic-interpretability?l=python) — browse for newer entrants (CausalGym, circuit-extraction tools, ViT-Prisma) rather than relying on a fixed list here, since this space moves fast.

---

## See also

- `research/starter-templates.md` — full project starters to fork, rather than individual libraries
- `ways-of-working/` — which tools apply to which of the 7 research scenarios, with architecture diagrams
- `templates/` — minimal runnable examples for each scenario

---

*Consolidated and corrected from the original `github_projects_and_templates.md` (preserved unedited in `research/originals/`). Corrections applied: Inspect attributed to UK AISI not Anthropic; star counts and "Active" statuses re-verified against the GitHub API rather than carried forward unchecked; TRLX demoted to historical/not-recommended and replaced by TRL/Unsloth/Axolotl/OpenRLHF; `Butanium/nnterp` updated to its current `ndif-team/nnterp` location; the "Scenario-to-Project Mapping" section removed since that responsibility now belongs to `ways-of-working/`.*
