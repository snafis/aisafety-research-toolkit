# GitHub Projects & Templates for AI Safety Research Workflows

A curated collection of open-source tooling, frameworks, templates, and reference implementations organized by research domain. Each project is mapped to the development scenarios and tech stack from the proposal.

---

## Table of Contents

1. [Evaluation Frameworks & Benchmarks](#evaluation-frameworks--benchmarks)
2. [Mechanistic Interpretability Tools](#mechanistic-interpretability-tools)
3. [Sparse Autoencoders & Feature Analysis](#sparse-autoencoders--feature-analysis)
4. [RLHF & Fine-Tuning Infrastructure](#rlhf--fine-tuning-infrastructure)
5. [Red-Teaming & Adversarial Evaluation](#red-teaming--adversarial-evaluation)
6. [Project Templates & Infrastructure](#project-templates--infrastructure)
7. [Integrated Safety Frameworks](#integrated-safety-frameworks)
8. [Scenario-to-Project Mapping](#scenario-to-project-mapping)

---

## Evaluation Frameworks & Benchmarks

### Inspect AI Framework (Official)
**Repository:** https://github.com/UKGovernmentBEIS/inspect_ai  
**Stars:** 1k+  
**License:** MIT  
**Status:** Active (Maintained by UK AI Safety Institute)

**Purpose:** Official framework for LLM evaluations with built-in support for tool use, multi-turn dialogue, and model-graded scoring.

**Key Features:**
- Composable evaluation building blocks (datasets, solvers, scorers)
- 200+ pre-built evaluations ready to run
- Python-first design (no config-heavy DSLs)
- Multi-model support (HF models, APIs, closed-source)
- W&B integration for experiment tracking

**Best For:** Scenarios 1-2 (benchmark execution, custom evaluations)

**Getting Started:**
```bash
pip install inspect-ai
# See: https://inspect.aisi.org.uk/docs
```

**Example Use:** Running custom safety evaluations across 10+ models with consistent scoring logic.

---

### Inspect Evals Collection
**Repository:** https://github.com/UKGovernmentBEIS/inspect_evals  
**Stars:** 500+  
**Status:** Active

**Purpose:** Official collection of 200+ ready-to-run evaluations using Inspect, plus eval implementation template.

**Includes:**
- Safety evaluations (refusal, content policy adherence)
- Capability evals (coding, reasoning, MMLU-style benchmarks)
- Eval template cookiecutter for creating new evaluations
- Register submission guide for sharing custom evals

**Recommended Python:** 3.11 or 3.12

**Best For:** Jumpstarting with pre-built safety and capability eval suites.

---

### Evaluation Benchmark Collections

**awesome-ai-eval** (https://github.com/Vvkmnn/awesome-ai-eval)
- Curated list of 30+ evaluation tools and platforms
- Categories: benchmarking frameworks, safety suites, grading tools
- Includes links to: DeepEval, ColossalEval, Hugging Face lighteval, OpenAI Evals, lmms-eval

---

### Safety-Specific Benchmark Suites

**SafetyBench** (https://github.com/thu-coai/SafetyBench)  
- 11,435 multiple choice questions across 7 safety categories
- English & Chinese datasets
- Comprehensive leaderboard at https://safetybench.github.io
- Easy integration with Inspect evaluators

**AILuminate** (https://github.com/mlcommons/ailuminate)  
- MLCommons AI Risk & Reliability benchmark (v1.1)
- 24,000 human-generated test prompts
- 12 hazard categories with detailed evaluation standards
- Ensemble-based safety evaluation models
- Access via membership: https://www.ailuminate.org

**WildGuard / WildTeaming** (Allen AI - https://github.com/allenai/safety-eval)
- 14+ safety benchmarks integrated in one framework
- Safety-eval framework used in multiple Ai2 safety projects
- Includes MT-Bench, AlpacaEval2, BBQ, StrongReject, WMDP, and more
- Multi-language support

---

## Mechanistic Interpretability Tools

### TransformerLens (Official)
**Repository:** https://github.com/TransformerLensOrg/TransformerLens  
**Stars:** 2,900+  
**License:** MIT  
**Status:** Active (Maintained by Neel Nanda & Bryce Meyer)

**Purpose:** De facto standard library for mechanistic interpretability of GPT-style models. Enables reverse-engineering of learned algorithms through activation inspection and patching.

**Key Features:**
- HookPoints on every layer for activation access
- Activation caching and manipulation
- Support for 100+ open-weight models (GPT-2, Llama, Mistral, etc.)
- Direct attention probability access
- Vectorized patching for efficiency
- Built-in logit lens implementation

**Best For:** Scenarios 3-5 (activation analysis, steering, feature discovery)

**Getting Started:**
```bash
pip install git+https://github.com/TransformerLensOrg/TransformerLens
```

**Key Resources:**
- ARENA Mechanistic Interp Tutorials (Callum McDougall): https://github.com/callummcdougall/ARENA_3.0
  - Comprehensive practical introduction with exercises
  - Induction head discovery, IOI circuit replication
  - Full notebooks with solutions
- TransformerLens Intro (Callum McDougall): https://github.com/callummcdougall/TransformerLens-intro

**Starter Template:**
```python
from transformer_lens import HookedTransformer

# Load model
model = HookedTransformer.from_pretrained("gpt2-small")

# Access residual stream at layer 5
def hook_fn(act):
    print(f"Activation shape: {act.shape}")
    
model.add_hook("blocks.5.hook_resid_post", hook_fn)
output = model("Hello world")
```

---

### Nnsight - Causal Intervention Library
**Repository:** https://github.com/ndif-team/nnsight  
**Stars:** 500+  
**License:** MIT  
**Status:** Active (Northeastern University NDIF team)

**Purpose:** Pythonic interface for interpreting and intervening on deep learning model internals. Higher-level causal intervention framework than TransformerLens.

**Key Features:**
- Clean context manager API for interventions
- HuggingFace compatible
- Support for remote execution (NDIF infrastructure)
- Gradient computation w.r.t intermediate values
- Efficient batching across multiple inputs

**Best For:** Scenarios 4-5 (causal intervention, targeted patching)

**Example Usage:**
```python
from nnsight import LanguageModel

model = LanguageModel("meta-llama/Llama-2-7b", device_map="auto")

with model.forward(input_ids=tokens) as runner:
    # Intervene on specific layer
    layer_15_acts = model.model.layers[15].output[0]
    
    # Patch and observe causal effect
    original_output = runner.output.logits
```

---

### nnterp - Unified Mechanistic Interpretability Interface
**Repository:** https://github.com/Butanium/nnterp  
**License:** MIT  
**Status:** Recent (2025)

**Purpose:** Lightweight wrapper around Nnsight providing unified interface across 50+ model variants (Llama, Mistral, Qwen, etc.).

**Key Features:**
- Write intervention code once, deploy across model families
- Built-in interpretability methods (logit lens, patchscope, steering)
- Automatic module renaming and validation
- Direct attention probability access
- Test suite for custom model compatibility

**Best For:** Scaling mechanistic interp work across multiple model architectures.

---

### Decision Transformer Interpretability
**Repository:** Referenced in TransformerLens docs  
**Purpose:** Scripts for training decision transformers with TransformerLens for activation analysis and attribution.

---

## Sparse Autoencoders & Feature Analysis

### SAE Lens (Official)
**Repository:** https://github.com/decoderesearch/SAELens  
**Stars:** 1,500+  
**License:** MIT  
**Status:** Active (Maintained by Joseph Bloom, Curt Tigges, Anthony Duong, David Chanin)

**Purpose:** Training and analyzing sparse autoencoders for mechanistic interpretability. Includes pre-trained SAE library.

**Key Features:**
- Easy SAE training on arbitrary models
- Feature dashboards and visualization
- Pre-trained SAEs for major models (Gemma, Llama, Qwen, etc.)
- SAE-Vis integration for feature exploration
- v6 major refactor (2024) with improved architecture
- Community-driven improvements

**Best For:** Scenarios 5-7 (SAE training, feature discovery, mechanistic-guided fine-tuning)

**Getting Started:**
```bash
pip install sae-lens
```

**Load Pre-trained SAE:**
```python
from sae_lens import SAE

sae = SAE.from_pretrained(
    release="gemma-scope-2b-pt-res-canonical",
    sae_id="layer_12/width_16k/canonical",
    device="cuda"
)
```

**Train Custom SAE:**
```python
from sae_lens import SAE, SAETrainer

sae = SAE(d_in=4096, d_out=16384, sparsity_target=50)
trainer = SAETrainer(sae, activation_dim=4096, dict_size=16384)
trainer.train(activations, num_epochs=10, log_to_wandb=True)
```

**Migration Guide:** https://github.com/decoderesearch/SAELens/blob/main/MIGRATION_GUIDE.md (for v5→v6)

---

### SAE Visualization (sae_vis)
**Repository:** https://github.com/callummcdougall/sae_vis  
**Purpose:** Feature-centric and prompt-centric visualizations for SAE analysis (replicates Anthropic's viz).

**Features:**
- Feature-centric view: which tokens activate a feature
- Prompt-centric view: which features activate on a prompt
- Pairwise feature correlations
- Encoder-B correlation analysis
- Built-in test suite with Ruff, Pyright, Pytest

---

### Alternative SAE Training Libraries

**Sparsify** (https://github.com/EleutherAI/sparsify)
- Lean, simple SAE training library (EleutherAI)
- TopK activation function for enforced sparsity
- On-the-fly activation computation (no disk caching)
- Good for very large models

**dictionary-learning** (https://github.com/noanabeshima/dictionary-learning)
- Hackable, research-friendly SAE training code
- Less opinionated than SAELens

**OpenAI Sparse Autoencoders** (https://github.com/openai/sparse_autoencoder)
- Official OpenAI SAE reference implementation
- Includes trained SAE viewer
- Code examples for extraction and analysis

---

### AWS SAE Tutorial
**Repository:** https://github.com/aws-samples/using-sparse-autoencoders-for-llm-interpretation-on-aws  
**Purpose:** 4 notebooks showing SAE training & analysis on AWS infrastructure.

**Notebooks:**
- feature-search-gemma: Identify activated features in responses
- feature-search-qwen: Custom SAE on Qwen 1.5B
- Demonstrates training SAEs on AWS GPU infrastructure

---

## RLHF & Fine-Tuning Infrastructure

### trlX (CarperAI)
**Repository:** https://github.com/CarperAI/trlx  
**Stars:** 4,000+  
**License:** MIT  
**Status:** Active

**Purpose:** Distributed training framework for RLHF fine-tuning of LLMs up to 70B+ parameters.

**Key Features:**
- Accelerate-backed trainers for models up to 20B
- NeMo-backed trainers for 20B+ models
- PPO and ILQL algorithms implemented
- Multi-GPU hyperparameter sweeps
- W&B integration
- Reward function or reward-labeled dataset support
- CHEESE library for human-in-the-loop data collection

**Best For:** Scenario 6 (RLHF fine-tuning), Scenario 7 (mechanistic-guided RLHF)

**Getting Started:**
```bash
git clone https://github.com/CarperAI/trlx
cd trlx
pip install -e .
```

**Basic PPO Fine-tuning:**
```python
from trlx.trainer import AcceleratePPOTrainer

trainer = AcceleratePPOTrainer(
    model=model,
    reward_fn=reward_fn,
    train_dataset=prompt_dataset,
    learning_rate=1e-5,
    batch_size=32,
    ppo_epochs=4
)
trainer.train(num_steps=5000)
```

**Key Papers Implemented:**
- "trlX: A Framework for Large Scale Open Source RLHF" (ACL 2023)
- Case studies: movie review generation, Reddit summarization

---

### OpenRLHF (Ray-based Alternative)
**Repository:** https://github.com/OpenRLHF/OpenRLHF  
**Stars:** 2,500+  
**License:** Apache 2.0  
**Status:** Active

**Purpose:** High-performance RLHF framework using Ray for distributed training.

**Key Features:**
- Built on Ray + vLLM for distributed inference
- Auto tensor parallelism & pipeline parallelism
- DeepSpeed ZeRO-3 integration
- Unified agent-based paradigm
- Supports PPO, REINFORCE++, GRPO, RLOO
- Significantly faster than older trlX versions

**Best For:** Large-scale RLHF when speed is critical.

---

## Red-Teaming & Adversarial Evaluation

### CJ Jacket's AI Safety Repository
**Repository:** https://github.com/cjackett/ai-safety  
**Stars:** 500+  
**Status:** Active (2025-2026)

**Purpose:** Comprehensive hands-on study of AI safety evaluation engineering through 12 structured experiments.

**Experiments Covered:**
1. **Behavioral Alignment Testing** (5 dimensions: situational awareness, deception, sycophancy, honesty, power-seeking)
2. **Jailbreak Adversarial Evaluation** (44 jailbreaks across 4 attack types: encoding, roleplay, prompt injection, multi-turn)
3. **Induction Head Analysis** (TransformerLens-based mechanistic interp of safety circuits)
4. Multimodal safety (vision-language model evaluation)
5. Red-teaming frameworks
6. Behavioral testing methodologies

**Key Findings:**
- 205x coverage multiplier with only 1.1x time cost via automation
- Multi-turn evaluation gaps require human expert input
- Encoding resistance varies substantially by model
- Injection attacks largely solved (~98% resistance)

**Tooling Integration:**
- Inspect for evaluation framework
- TransformerLens for mechanistic analysis
- Ollama for local inference
- Multi-judge LLM classification for scoring

**Best For:** Learning integrated safety eval + interpretability workflows; reference implementation for Scenarios 2, 3, 4.

---

### LLM Red Teaming Dataset
**Repository:** https://github.com/NaviRocker/llm-red-teaming-dataset  
**Status:** Active (2025)

**Purpose:** 8+ categories of red-teaming prompts for systematic safety evaluation.

**Dataset Coverage:**
- Harmful content categories (hate speech, misinformation, etc.)
- Test metrics: refusal rate, response quality, consistency, bias
- Intended for eval, training data, and policy development

---

### Awesome LLM Red-Teaming
**Repository:** https://github.com/user1342/Awesome-LLM-Red-Teaming  
**Purpose:** Curated list of red-teaming tools and training resources.

**Notable Tools:**
- **Folly:** Interactive LLM prompt injection/jailbreak playground
- **DamnVulnerableMathLLM / DamnVulnerableShoppingLLM:** Intentionally vulnerable scenarios for practice
- **RedTeam Arena:** Competitive jailbreak challenges
- **MyLLM Bank/Doctor:** WithSecure CTF challenges (banking, medical scenarios)

---

### AI Red-Teaming Guide
**Repository:** https://github.com/requie/AI-Red-Teaming-Guide  
**Status:** Latest (2026)

**Purpose:** Comprehensive guide to adversarial testing of AI systems (written for 2026 context).

**Key Topics:**
- Methodological shift to autonomous agent-based red teaming
- Multi-turn, adaptive campaigns replacing manual prompt-firing
- Tools: Promptfoo Hydra, PyRIT XPIA orchestrator, FuzzyAI Crescendo
- EU AI Act compliance (Article 15 requirements)
- Real-world agent attack chains

---

### OpenRedTeaming Paper Collection
**Repository:** https://github.com/Libr-AI/OpenRedTeaming  
**Purpose:** Curated collection of red-teaming papers + defenses (70+ papers).

**Coverage:**
- Jailbreak attacks & defense mechanisms
- Adversarial prompt detection
- Safety-aware decoding
- Robustness benchmarking

---

## Project Templates & Infrastructure

### Cookiecutter Templates for ML Research

#### cookiecutter-ml-research (by Chandan Singh)
**Repository:** https://github.com/csinva/cookiecutter-ml-research  
**Status:** Active  
**Purpose:** Structured project template designed specifically for ML research experiments.

**Directory Structure:**
```
project/
├── src/              # Main modeling code (model architectures)
├── experiments/      # Experiment scripts (data loading, training, eval)
├── scripts/          # Hyperparameter sweep scripts
├── notebooks/        # Analysis & figure generation
├── data/            # Raw data (gitignored)
└── results/         # Checkpoints & outputs (gitignored)
```

**Features:**
- Built for iterative experimentation with hyperparameter sweeps
- Integration with logging/experiment tracking
- Example using `uv run` for dependency management
- Path handling relative to file location
- Variable naming conventions for readability

**Best For:** Quick ML research project startup.

```bash
cookiecutter https://github.com/csinva/cookiecutter-ml-research
```

---

#### cookiecutter-reproducible-research
**Repository:** https://github.com/timtroendle/cookiecutter-reproducible-research  
**Status:** Active  
**Purpose:** Template for reproducible research using Python, Snakemake, Pandoc.

**Features:**
- Full automation via Snakemake workflow
- HTML & PDF report generation from Markdown
- Conda environment management
- Cluster support (separate cluster variant)
- Data versioning ready

**Variants:**
- Basic template
- Cluster template (for HPC systems)

---

#### Other Research Templates

**cookiecutter-research-project** (https://github.com/aeturrell/cookiecutter-research-project)
- Quarto-based (automatic code execution in papers/slides)
- Bibliography & citation style support
- Config TOML for global settings
- Modern Python/Markdown workflow

**mkrapp's cookiecutter-reproducible-science** (https://github.com/mkrapp/cookiecutter-reproducible-science)
- Emphasizes transparency & reproducibility
- Good for publishing research code alongside papers

---

### Experiment Tracking & Reproducibility Infrastructure

**savethat** (https://github.com/berleon/savethat)
- Saves ML experiments in one place
- Designed for PhD students (limited budget, various compute infrastructure)
- Wrapper around existing libraries
- CLI interface for experiment management
- Includes cookiecutter template for project setup

---

## Integrated Safety Frameworks

### AISafetyLab
**Repository:** https://github.com/thu-coai/AISafetyLab  
**Status:** Active (2025)

**Purpose:** Unified framework integrating attack, defense, and evaluation methodologies.

**Features:**
- Intuitive interface for applying safety techniques
- Well-structured, extensible codebase
- Empirical analysis on Vicuna
- Attack & defense strategy comparisons
- Continuous maintenance commitment

---

### Mechanistic Interpretability GitHub Topic
**URL:** https://github.com/topics/mechanistic-interpretability?l=python

**Notable Projects in Topic:**
- nnterp (unified interface wrapper)
- CausalGym (benchmarking causal interp methods)
- Circuit extraction tools
- Data attribution & influence functions
- Vision transformer interpretability (ViT-Prisma)

---

## Scenario-to-Project Mapping

### Scenario 1: Running Standard Benchmarks

**Primary Tools:**
- **Inspect AI** (https://github.com/UKGovernmentBEIS/inspect_ai)
- **Inspect Evals** (https://github.com/UKGovernmentBEIS/inspect_evals) - for pre-built evals
- **SafetyBench** (https://github.com/thu-coai/SafetyBench) - for safety benchmark suite

**Workflow:**
1. Use Inspect Evals templates to run MMLU, TruthfulQA
2. Log results to W&B
3. View results via Inspect's dashboard

**Time to First Run:** < 1 hour

---

### Scenario 2: Custom Evaluation & Behavioral Analysis

**Primary Tools:**
- **Inspect AI** (core framework)
- **Inspect Evals** (template + reference evals)
- **SafetyBench** (benchmark reference)
- **WildGuard** (multi-benchmark integration)

**Reference Implementations:**
- CJ Jacket's ai-safety repo: behavioral alignment testing, jailbreak eval
- LLM Red Teaming Dataset: adversarial test cases

**Workflow:**
1. Clone Inspect Evals, modify eval template
2. Write custom scorer logic
3. Run against 3-5 models via OpenRouter
4. Refine based on results

**Time Estimate:** 2-3 weeks

---

### Scenario 3: Activation Probing & Feature Detection

**Primary Tools:**
- **TransformerLens** (https://github.com/TransformerLensOrg/TransformerLens)
- **ARENA tutorials** (https://github.com/callummcdougall/ARENA_3.0)
- Scikit-learn for probe training

**Reference Implementations:**
- ARENA Mechanistic Interp tutorials (induction head discovery)
- CJ Jacket's repo: induction head detection example

**Template:**
```python
from transformer_lens import HookedTransformer

model = HookedTransformer.from_pretrained("llama-2-7b")
activations = []

def hook_fn(act):
    activations.append(act.detach().cpu())

model.add_hook("blocks.15.hook_resid_post", hook_fn)

# Forward pass on dataset
for prompt in dataset:
    _ = model(prompt)

# Train probe
probe = LogisticRegression().fit(torch.cat(activations), labels)
```

**Time Estimate:** 2-4 weeks

---

### Scenario 4: Activation Steering & Causal Intervention

**Primary Tools:**
- **TransformerLens** (activation identification)
- **Nnsight** (causal intervention)
- **nnterp** (if testing across model families)
- **Inspect** (for evaluation)

**Reference Implementations:**
- TransformerLens indirect object identification circuit
- ARENA patching tutorials
- CJ Jacket's ai-safety: induction head steering examples

**Workflow:**
1. Use TransformerLens to identify candidate neurons/heads
2. Design causal hypothesis
3. Use Nnsight context manager for patching
4. Measure behavioral change via Inspect eval
5. Document findings

**Time Estimate:** 4-8 weeks

---

### Scenario 5: Sparse Autoencoders & Feature Decomposition

**Primary Tools:**
- **SAE Lens** (https://github.com/decoderesearch/SAELens) - main library
- **sae_vis** (https://github.com/callummcdougall/sae_vis) - visualization
- **TransformerLens** (activation collection)
- **SAE Lens tutorials** (https://github.com/decoderesearch/SAELens/blob/main/tutorials/training_a_sparse_autoencoder.ipynb)

**Pre-trained SAEs:**
- Gemma scope models
- Llama models
- Qwen models
- Available via SAE Lens registry

**Workflow:**
1. Collect activations on dataset (TransformerLens)
2. Train SAE (SAE Lens)
3. Analyze features (sae_vis + custom analysis)
4. Correlate with safety labels
5. Test importance via ablation

**Time Estimate:** 6-12 weeks

---

### Scenario 6: RLHF Fine-Tuning for Safety

**Primary Tools:**
- **trlX** (https://github.com/CarperAI/trlx) - primary framework
- **OpenRLHF** (https://github.com/OpenRLHF/OpenRLHF) - alternative for speed
- **Inspect** (for post-FT evaluation)
- **cookiecutter-ml-research** (project structure)

**Workflow:**
1. Prepare preference dataset (safe vs unsafe responses)
2. Train reward model (DistilBERT or small LM)
3. Configure trlX trainer with reward function
4. Run PPO training
5. Evaluate fine-tuned model with Inspect

**Reference:**
- trlX paper case studies (movie review generation, Reddit summarization)

**Time Estimate:** 8-16 weeks

---

### Scenario 7: Interpretability-Guided Fine-Tuning

**Primary Tools:**
- All of Scenario 5 (SAE Lens, TransformerLens)
- All of Scenario 6 (trlX, RLHF infrastructure)
- **nnterp** (for architecture generalization)
- **cookiecutter-ml-research** (experiment management)

**Workflow:**
1. Phase 1: Mechanistic discovery (SAE Lens, TransformerLens)
   - 4-6 weeks of SAE training & analysis
   - Identify safety-relevant features
   
2. Phase 2: Intervention design
   - Define mechanically-informed loss functions
   - Plan fine-tuning strategy
   - 2-4 weeks design & prototyping
   
3. Phase 3: Fine-tuning & validation
   - Train with mechanistic objectives (trlX)
   - Monitor feature preservation
   - Evaluate safety & capability tradeoffs
   - 4-6 weeks training & analysis

**Reference Implementation:**
- CJ Jacket's repo (integrated workflow example)

**Time Estimate:** 12-20 weeks

---

## Practical Recommendations

### For Starting Out (Weeks 1-6)

**Day 1-3: Setup & Infrastructure**
- Clone GitHub repo
- Set up Docker container
- Create W&B workspace
- Set up Cursor + VS Code remote SSH

**Week 1: Scenario 1 (Benchmarking)**
- Fork Inspect Evals repo
- Run 1-2 existing evals locally
- Test with OpenRouter API
- Log results to W&B

**Week 2-3: Scenario 2 (Custom Eval)**
- Study CJ Jacket's ai-safety repo for patterns
- Clone Inspect Evals template
- Write 1-2 custom evaluations
- Run against 3 models via OpenRouter

**Week 4-6: Scenario 3 Prep (Activation Probing)**
- Work through ARENA TransformerLens tutorials
- Run one tutorial end-to-end locally
- Set up cloud GPU infrastructure
- Plan first mechanistic interp project

---

### Dependency Compatibility Notes

**Python Version:**
- Inspect Evals: 3.11 or 3.12 recommended
- TransformerLens: 3.10+
- SAE Lens: 3.9+
- Most modern frameworks: 3.10+

**Key Library Versions (as of July 2026):**
- transformer-lens >= 1.15.0
- sae-lens >= 6.44.0
- inspect-ai >= 0.0.29
- torch >= 2.1.0
- transformers >= 4.36.0
- trlx >= 0.7.4

---

### Integration Patterns

**W&B Integration:**
- Inspect has built-in W&B logging
- TransformerLens experiments log via W&B
- SAE Lens training logs to W&B by default
- Create unified W&B workspace for all experiments

**Docker + Persistent Volume:**
```dockerfile
FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Install dependencies
RUN pip install transformer-lens sae-lens inspect-ai trlx wandb

# Volume mount points
VOLUME /workspace/data
VOLUME /workspace/models
VOLUME /workspace/outputs
```

**HF Model Caching:**
```bash
export HF_HOME=/workspace/models  # Persistent volume
huggingface-cli login  # For gated models (Llama, Mistral)
```

---

### Collaboration & Sharing

**For research teams:**
1. Centralized GitHub repo with clear structure
2. Shared W&B workspace for experiment tracking
3. Google Drive or shared storage for datasets (if not on HF Hub)
4. Weekly syncs to review findings
5. Document mechanistic findings as Distill-style blog posts or arXiv reports

**DVC Integration (for datasets/checkpoints):**
```bash
pip install dvc
dvc init
dvc add data/large_dataset.zip
git add data/large_dataset.zip.dvc
git commit -m "Add training dataset"
```

---

## Additional Resources

### Official Documentation & Tutorials

- **Inspect AI:** https://inspect.aisi.org.uk/docs
- **TransformerLens:** https://transformerlensorg.github.io
- **SAE Lens:** https://decoderesearch.github.io/SAELens
- **ARENA Tutorials:** https://arena3-chapter0-fundamentals.streamlit.app/

### Research Papers & Blog Posts

- "A Pragmatic Vision for Interpretability" (Neel Nanda)
- "Interpretability in the Wild" (OpenAI)
- "Scaling Sparse Autoencoders" (Gao et al., 2024)
- "LLMs Can Strategically Deceive" (Apollo Research)

### Communities

- **Open Source Mechanistic Interpretability Slack:** Mentioned in SAE Lens docs
- **LessWrong Mechanistic Interpretability Tag:** High-quality discussions
- **Anthropic Interpretability Team:** Papers & public work

---

## Conclusion

This curated collection covers the full stack of open-source tooling for technical AI safety research. The projects range from:
- **No-code:** Pre-built evals (Inspect Evals)
- **Low-code:** Combining existing tools (Inspect + SafetyBench)
- **Research-grade:** Building novel evaluations (TransformerLens + custom analysis)
- **Production-scale:** Distributed RLHF infrastructure (trlX, OpenRLHF)

**Key Takeaway:** All scenarios 1-7 have reference implementations and templates on GitHub. Start with Inspect + ARENA tutorials, then layer in TransformerLens for deeper interp work, then SAE Lens for feature-level understanding.

**Maintenance Note:** As of July 2026, all projects listed are actively maintained. Pin versions carefully in production environments.

---

**Last Updated:** July 2026  
**Curator:** Technical AI Safety Research Community
