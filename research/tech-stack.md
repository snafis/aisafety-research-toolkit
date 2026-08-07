# Technical AI Safety Research: Tech Stack

Background research on tool selection for open-weight model evaluation and mechanistic interpretability research. This is reference material, not a runbook — for the authoritative per-scenario stack, diagrams, and runnable examples, see `ways-of-working/`, `templates/`, and `job-aid/` at the repo root. Where this document and those disagree, the other three win; they're actively maintained, this one is a research snapshot.

**Key principles:**
- Cloud-first GPU infrastructure with local development fallback
- Unified model access (both local and via API)
- Reproducible evaluation and experimentation
- Progressive complexity: start with standardized benchmarks, advance to mechanistic research

**Version policy:** this document deliberately does not hardcode package version numbers. Pin versions via `uv add <package>` at setup time and let the lockfile track them — a number written into a markdown file goes stale within weeks and can't be trusted months later.

---

## 1.1 Model & Inference Layer

**Purpose:** load, serve, and run inference on open-weight models

| Tool | Purpose | Notes |
|------|---------|-------|
| **Hugging Face Hub** | Model source & distribution | Primary repository for open-weight models |
| **Transformers** | Model loading & forward passes | Industry-standard PyTorch library |
| **vLLM** | Efficient inference backend | Serving at scale; pairs well with Inspect for eval workloads |
| **Text-generation-webui** | Interactive model interface | Useful for exploratory testing; lighter than vLLM for single-model work |
| **llama.cpp** | Local CPU/Metal/CUDA inference | Runs quantized (GGUF) models on a laptop — Apple Silicon Metal backend makes this the natural choice for local inference on a Mac; no cloud dependency |
| **Ollama** | Local inference, batteries-included | Wraps llama.cpp with a simple pull/run CLI and an OpenAI-compatible local server; lower friction than llama.cpp directly when you just want a model running fast |

**Local vs API vs on-laptop:**
- Local cloud GPU: mechanistic interpretability, activation steering, SAE training — anything that needs raw activations (llama.cpp/Ollama don't expose these; use Transformers/TransformerLens/nnsight instead)
- API (OpenRouter or similar): benchmark execution, rapid model comparison, eval iteration — anything that only needs input/output pairs
- On-laptop (llama.cpp/Ollama, quantized GGUF): smoke-testing a workflow before spending cloud GPU money, running a fine-tuned LoRA adapter's merged weights locally after training, offline/no-cost iteration on prompts or eval logic

## 1.1a Typical workflow: local dev + cloud training + local inference

The cheapest loop for scenarios that involve fine-tuning (Scenarios 6–7) or any GPU-bound step doesn't run everything in the cloud — it treats the cloud GPU as a short-lived, narrowly-scoped step bracketed by local work:

```
Mac (local)
├─ Code & debug in VS Code / Cursor
├─ Local inference via llama.cpp or Ollama (quantized GGUF)
└─ Validate the pipeline on a handful of examples before spending on GPU time

Cloud GPU (Lambda Labs, vast.ai, or RunPod)
├─ SSH in, run the training/fine-tuning script (e.g. LoRA via Unsloth or Axolotl)
├─ Download the resulting adapter weights (tens to low hundreds of MB, not the full model)
└─ Tear the instance down — cost is per-run, typically single-digit dollars for a LoRA run at hello-world/small scale

Mac (local, again)
├─ Load the fine-tuned LoRA weights onto the base model
├─ Run the quantized model locally via llama.cpp/Ollama
└─ No further cost until the next training iteration
```

**Why this matters for cost control:** the expensive step (training) is isolated to a short, metered cloud session, while iteration, debugging, and inference on the result all happen locally at no marginal cost. This is the pattern to default to for Scenarios 6–7 in `ways-of-working/`, and it's why those templates should produce small artifacts (LoRA adapters, not full merged checkpoints) that are cheap to pull back down to a laptop. The cloud-GPU step here is described manually (SSH in, run, download, tear down); see `ways-of-working/core-stack.md`'s version of this loop for an optional SkyPilot automation of that step.

**vast.ai** as a cloud GPU option: a spot-priced GPU marketplace, generally the cheapest of the on-demand options (cheaper than Lambda Labs, comparable to or below RunPod depending on availability) — a reasonable default for the training leg of this loop when cost matters more than guaranteed availability. Lambda Labs trades some of that price for more consistent uptime; RunPod sits between the two. See §1.7 below.

## 1.2 Evaluation Framework

**Purpose:** design, execute, and track evaluations across models

| Tool | Purpose | Notes |
|------|---------|-------|
| **Inspect** | Primary eval framework | Built and maintained by the **UK AI Security Institute (AISI)** with Meridian Labs, not Anthropic — a common misattribution worth correcting explicitly. (The institute renamed itself from "AI Safety Institute" in Feb 2025; same AISI acronym, different expansion — use "Security" going forward.) Unified API for model testing and custom scorers. |
| **lighteval** | Standard benchmark reproduction | Hugging Face's eval library; what most public leaderboards run under the hood. Good complement to Inspect when you need to match a published benchmark score exactly. |
| **lm-evaluation-harness** | Standardized benchmark suite | EleutherAI's harness; older and less ergonomic for custom safety tasks than Inspect, but still widely used as a reference implementation. |

**Selection:** Inspect as primary (safety-specific evals, custom solvers/scorers); lighteval or lm-evaluation-harness when you need to reproduce a standard published benchmark number exactly.

## 1.3 Mechanistic Interpretability & Analysis

**Purpose:** understand and intervene in model internals

| Tool | Purpose | Notes |
|------|---------|-------|
| **TransformerLens** | Activation analysis & steering | Hook into residual streams, attention heads, MLPs; de facto standard for GPT-style mechanistic interp |
| **nnsight** | Causal intervention & patching | Higher-level interface for causal analysis; supports remote execution on larger models via NDIF infrastructure |
| **nnterp** | Unified interface over nnsight | Wraps nnsight with a consistent API across model families (Llama, Mistral, Qwen, etc.) — useful once you're testing a finding across multiple architectures |
| **SAE Lens** | Sparse autoencoders | Train and analyze SAEs; ships with a registry of pre-trained SAEs for major model families (Gemma Scope, Llama, Qwen) so you often don't need to train your own |
| **Neuronpedia** (optional) | Hosted SAE feature browser | Public dashboard for exploring pre-trained SAE features without running anything locally — useful for orientation before committing to your own SAE training run |

**Usage pattern:** TransformerLens for exploration, nnsight for focused interventions, SAE Lens for feature decomposition. Check SAE Lens's registry (and Neuronpedia) for an existing SAE before training one from scratch.

## 1.4 Fine-Tuning & Training

**Purpose:** adapt and optimize models for safety properties

This section previously named TRLX (`CarperAI/trlx`) as the primary RLHF framework. TRLX has had no commits since January 2024 and should be treated as retired — the ecosystem has moved on. Current recommendation:

| Tool | Purpose | Notes |
|------|---------|-------|
| **TRL** (Hugging Face) | SFT, DPO, PPO, GRPO | The default choice for preference-tuning and RLHF now that TRLX is inactive; actively maintained, tightly integrated with Transformers/PEFT |
| **Unsloth** | Fast LoRA/QLoRA fine-tuning | Single-GPU efficiency-focused; the most widely adopted tool for low-budget fine-tuning work, good fit for hello-world-scale experiments |
| **Axolotl** | Config-driven multi-method fine-tuning | YAML-configured; good fit for teams that want reproducible, declarative configs across many runs rather than hand-written training scripts |
| **OpenRLHF** | Distributed RLHF at scale | Ray + vLLM based; the choice once a single GPU isn't enough — supports PPO, REINFORCE++, GRPO, RLOO |
| **PEFT** | Parameter-efficient fine-tuning (LoRA, QLoRA) | Underlying adapter library; used internally by TRL and Axolotl, also usable standalone |
| **Accelerate** | Distributed training | Multi-GPU and mixed-precision training |
| **bitsandbytes** | Quantized training | 8-bit / 4-bit fine-tuning on consumer or mid-tier GPUs |

**Selection guidance:**
- Single GPU, tight budget, want speed → **Unsloth**
- Reproducible team workflows, many config variants → **Axolotl**
- RLHF/DPO specifically, staying inside the HF ecosystem → **TRL**
- Multi-GPU distributed RLHF at scale → **OpenRLHF**

## 1.5 Experiment Tracking & Reproducibility

**Purpose:** log, compare, and version experiments

| Tool | Purpose | Notes |
|------|---------|-------|
| **Weights & Biases** | Experiment tracking & dashboards | Track hyperparameters, metrics, and checkpoints across all work |
| **trackio** | Lightweight HF-native tracking | Simpler alternative to W&B when you want to stay inside the Hugging Face ecosystem and don't need W&B's full feature set |
| **DVC** | Data & model versioning | Version datasets and checkpoints; integrates with Git |
| **Hydra** | Configuration management | Scale from simple scripts to complex multi-model experiments |

**Usage:** W&B (or trackio) for real-time monitoring, DVC for reproducibility, Hydra for config organization.

## 1.6 Development Environment

**Purpose:** code development, debugging, and exploration

| Tool | Purpose | Notes |
|------|---------|-------|
| **Cursor** | Local development with AI assistance | Context-aware coding |
| **VS Code** | Cloud GPU development | Remote SSH for sustained work on cloud instances |
| **Jupyter/IPython** | Interactive exploration | Prototyping mechanistic interp and analysis |
| **Git/GitHub** | Version control | Central repo for code across local and cloud |
| **uv** | Python environment management | Standing convention for all Python work in this toolkit — no bare `pip`/`venv` |

**Selection:** Cursor locally, VS Code remotely; both against the same GitHub repo.

## 1.7 Infrastructure & Deployment

**Purpose:** compute and storage for experiments

| Tool | Purpose | Notes |
|------|---------|-------|
| **Hugging Face Jobs** | Serverless GPU for batch runs | Pay-per-second, no server to manage; good fit for eval runs (`uv` scripts, PEP 723) |
| **Modal** | Serverless GPU inference | Alternative to HF Jobs for inference-heavy pipelines |
| **Lambda Labs / RunPod / vast.ai** | On-demand GPU rental | Persistent SSH-accessible boxes. vast.ai is generally the cheapest (spot marketplace, variable availability); RunPod is a middle ground (spot/community pricing); Lambda Labs costs more but is the most reliable/consistent — necessary for interactive interpretability work where you keep a model resident across a session |
| **Persistent volume storage** | Model and data storage | Mount across cloud instances; use for HF model cache and checkpoints |
| **Docker** | Containerization | Reproducible environments across machines |
| **SkyPilot** (optional) | Multi-cloud GPU orchestration | Automates the provision/sync/run/teardown cycle for the Lambda/RunPod/vast.ai row above from one YAML task, instead of a manual SSH session per run — see `research/tooling-directory.md` and `ways-of-working/core-stack.md` |

**Selection:** HF Jobs/Modal for inference-heavy batch evals (spin up, run, tear down); Lambda/RunPod/vast.ai for interactive mechanistic interp or training work that needs a persistent session — pick vast.ai by default for short, cheap training runs (see §1.1a), Lambda when reliability matters more than price. Reach for SkyPilot on top of whichever provider once you're running that loop often enough that automating the manual SSH step pays for itself.

---

## Cost bands (rough, reverify before budgeting)

These are ballpark figures carried over from the original planning pass — treat as a starting estimate to sanity-check against current cloud pricing, not a quote.

| Activity level | Monthly estimate |
|---|---|
| Light (evaluation focus, mostly API) | $350–750/month |
| Medium (mixed eval + light interp) | $1,150–1,750/month |
| Heavy (serious mechanistic work, sustained GPU) | $2,500–3,600/month |

Per-scenario cost bands live in `ways-of-working/` next to the scenario they apply to.

## Critical success factors

**Technical**
- Pin dependencies via lockfile (`uv.lock`), not hardcoded doc versions
- Log every experiment to W&B/trackio — never lose results
- Structure the repo to support progressive complexity (see `ways-of-working/`, `templates/`, `job-aid/`)

**Infrastructure**
- Persistent storage for checkpoints and datasets — don't lose them on instance termination
- Version important results with DVC or cloud storage
- Monitor cloud GPU usage; set spend alerts

**Research**
- State a hypothesis before each experiment
- Prefer fast, cheap iterations over large, slow ones
- Keep research notes; mechanistic findings often make sense only in hindsight, months later
- Write up findings so they're interpretable to others, not just to future-you

## Team & collaboration

- Weekly research syncs with documented hypotheses and results
- Shared experiment-tracking workspace (W&B/trackio) for real-time visibility
- This repo as source of truth for methodology and findings
- Document mechanistic interp findings in a format built for scrutiny (clear writeup with reproducible code), not just a Slack message

---

*Consolidated from the original `ai_safety_tech_proposal.md` (preserved unedited in `research/originals/`). Superseded relative to the original: the per-scenario deep dives, code examples, and week-by-week implementation timeline — those now live in `ways-of-working/`, `templates/`, and `job-aid/` respectively, and this document no longer duplicates them.*
