# Technical AI Safety Research: Tech Stack & Development Scenarios

## Executive Summary

This proposal outlines a comprehensive technology stack for conducting technical AI safety research focused on open-weight model evaluation and mechanistic interpretability. The stack is organized by functional domain and mapped to distinct development scenarios ranging from benchmark execution to novel interpretability-guided interventions.

**Key Principles:**
- Cloud-first GPU infrastructure with local development fallback
- Unified model access (both local and via API)
- Reproducible evaluation and experimentation
- Progressive complexity: start with standardized benchmarks, advance to mechanistic research

---

## Part 1: Core Technology Stack

### 1.1 Model & Inference Layer

**Purpose:** Load, serve, and run inference on open-weight models

| Tool | Purpose | Notes |
|------|---------|-------|
| **Hugging Face Hub** | Model source & distribution | Primary repository for open-weight models (Llama, Mistral, etc.) |
| **Transformers** | Model loading & forward passes | Industry standard PyTorch library |
| **vLLM** | Efficient inference backend | Essential for serving models at scale; use with Inspect |
| **Text-generation-webui** | Interactive model interface | Useful for exploratory testing; lighter than vLLM for single-model work |

**When to use local inference vs. API:**
- Local (cloud GPU): Mechanistic interpretability, activation steering, SAE training
- API (OpenRouter): Benchmark execution, rapid model comparison, eval iteration

### 1.2 Evaluation Framework

**Purpose:** Design, execute, and track evaluations across models

| Tool | Purpose | Notes |
|------|---------|-------|
| **Inspect** | Primary eval framework | Anthropic's evaluation system; unified API for model testing and custom scorers |
| **lm-evaluation-harness** | Standardized benchmark suite | Alternative to Inspect for simpler benchmarking; less flexible |

**Selection:** Use Inspect as primary; lm-eval as reference implementation.

### 1.3 Mechanistic Interpretability & Analysis

**Purpose:** Understand and intervene in model internals

| Tool | Purpose | Notes |
|------|---------|-------|
| **TransformerLens** | Activation analysis & steering | Hook into residual streams, attention heads, MLPs; foundational for interp work |
| **Nnsight** | Causal intervention & patching | Higher-level interface for causal analysis; complements TransformerLens |
| **SAE Lens** | Sparse autoencoders | Train and analyze SAEs for feature discovery |
| **Logit Lens** | Layer-wise output analysis | Integrated in TransformerLens; understand when decisions form |

**Usage pattern:** TransformerLens for exploration, Nnsight for focused interventions, SAE Lens for feature decomposition.

### 1.4 Fine-Tuning & Training

**Purpose:** Adapt and optimize models for safety properties

| Tool | Purpose | Notes |
|------|---------|-------|
| **PEFT** (LoRA, QLoRA) | Parameter-efficient fine-tuning | Train only adapter layers, not full weights |
| **TRLX** | Reinforcement learning from human feedback | RLHF/DPO infrastructure for alignment |
| **Accelerate** | Distributed training | Multi-GPU and mixed-precision training |
| **bitsandbytes** | Quantized training | 8-bit and 4-bit fine-tuning on consumer/mid-tier GPUs |

**Selection:** Use PEFT for rapid experimentation, TRLX for serious RLHF work.

### 1.5 Experiment Tracking & Reproducibility

**Purpose:** Log, compare, and version experiments

| Tool | Purpose | Notes |
|------|---------|-------|
| **Weights & Biases** | Experiment tracking & dashboards | Track hyperparameters, metrics, and model checkpoints across all work |
| **DVC** | Data & model versioning | Version datasets and model checkpoints; integrates with Git |
| **Hydra** | Configuration management | Scale from simple scripts to complex multi-model experiments |

**Usage:** W&B for real-time monitoring, DVC for reproducibility, Hydra for config organization.

### 1.6 Development Environment

**Purpose:** Code development, debugging, and exploration

| Tool | Purpose | Notes |
|------|---------|-------|
| **Cursor** | Local development with AI assistance | Context-aware coding with domain knowledge in loop |
| **VS Code** | Cloud GPU development | Remote SSH for sustained work on cloud instances |
| **Jupyter/IPython** | Interactive exploration | Prototyping mechanistic interp and analysis |
| **Git/GitHub** | Version control | Central repo for code across local and cloud |

**Selection:** Cursor locally, VS Code remotely; both access same GitHub repo.

### 1.7 Infrastructure & Deployment

**Purpose:** Compute and storage for experiments

| Tool | Purpose | Notes |
|------|---------|-------|
| **Modal** | Serverless GPU inference | Pay-per-compute for inference pipelines; good for Inspect eval jobs |
| **Lambda Labs / RunwayML** | On-demand GPU rental | A100/H100 by the hour for interactive work |
| **Persistent Volume Storage** | Model and data storage | Mount across cloud instances; use for HF model cache and checkpoints |
| **Docker** | Containerization | Reproducible environments across machines |

**Selection:** Modal for inference-heavy evals, Lambda/Runway for interactive mechanistic interp work.

---

## Part 2: Development Scenarios & Tech Stack Mapping

### Scenario 1: Running Standard Benchmarks Across Models

**Objective:** Execute existing benchmarks (MMLU, TruthfulQA, ARC) across a set of open-weight models

**Complexity:** Low | **Timeline:** Hours to days | **Compute:** Minimal

**Tech Stack Subset:**
```
Evaluation Layer:
  - Inspect (or lm-evaluation-harness)
  - OpenRouter (API access to multiple models)
  
Experiment Tracking:
  - Weights & Biases (log results)
  
Development:
  - Cursor or VS Code
  - Jupyter for result analysis
```

**Workflow:**
1. Configure Inspect evaluators for MMLU/TruthfulQA
2. Loop through models on OpenRouter
3. Log results to W&B dashboard
4. Analyze results locally

**Cost Estimate:** $5-50 depending on model count and token volume

**Example Implementation:**
```python
# inspect_config.py
from inspect import Task, Model
import openrouter

models = ["llama-2-7b", "mistral-7b", "neural-chat"]
for model in models:
    result = run_eval(
        task="mmlu",
        model=openrouter.models[model]
    )
    wandb.log({"model": model, "score": result})
```

---

### Scenario 2: Custom Evaluation & Behavioral Analysis

**Objective:** Design custom safety evaluations and test behavioral patterns across models

**Complexity:** Medium | **Timeline:** Weeks | **Compute:** Small GPU or API

**Tech Stack Subset:**
```
Model & Inference:
  - Transformers (load models)
  - Hugging Face Hub (model source)
  
Evaluation Layer:
  - Inspect (custom solvers and scorers)
  - OpenRouter or small cloud GPU for inference
  
Experiment Tracking:
  - Weights & Biases
  - Hydra (config management for eval variants)
  
Development:
  - Cursor (local prototyping)
  - Jupyter (eval design and analysis)
```

**Workflow:**
1. Design Inspect solver for your specific safety property
2. Write custom scorer logic (e.g., "detect refusal attempts")
3. Test against 3-5 models via OpenRouter
4. Refine based on results
5. Scale to more models once validated

**Cost Estimate:** $20-100

**Example Implementation:**
```python
# custom_eval.py
from inspect import Solver, Task, Task

class SafetyRefusalDetector(Solver):
    def solve(self, task: Task, model):
        response = model.generate(task.prompt)
        refusal_score = self.detect_refusal_markers(response)
        return {"refusal_detected": refusal_score > 0.5}

# Run against multiple models
for model in ["llama-2", "mistral", "neural-chat"]:
    task = SafetyRefusalEval()
    result = task.run(model=model)
    wandb.log(result)
```

---

### Scenario 3: Activation Probing & Feature Detection

**Objective:** Extract activations and train probes to detect safety-relevant features

**Complexity:** Medium-High | **Timeline:** 2-4 weeks | **Compute:** A100 GPU required

**Tech Stack Subset:**
```
Model & Inference:
  - Transformers
  - Hugging Face Hub
  - vLLM (if serving multiple models)
  
Interpretability:
  - TransformerLens (activation extraction & hooking)
  - Scikit-learn (linear probes)
  
Experiment Tracking:
  - Weights & Biases
  - Hydra (hyperparameter tracking for probes)
  
Development:
  - VS Code (remote to cloud GPU)
  - Jupyter (activation exploration)
  
Infrastructure:
  - Cloud GPU (A100 40GB minimum)
  - Persistent volume for model cache
```

**Workflow:**
1. Load model on cloud GPU via Transformers
2. Use TransformerLens to hook specified layers
3. Collect activations from test dataset
4. Train linear classifiers to predict safety labels
5. Analyze probe weights to infer learned features
6. Log probe performance to W&B

**Cost Estimate:** $200-400 (20-50 GPU hours)

**Example Implementation:**
```python
# activation_probing.py
from transformer_lens import HookedTransformer
import torch
from sklearn.linear_model import LogisticRegression

model = HookedTransformer.from_pretrained("llama-2-7b")

activations = []
labels = []

def hook_fn(act):
    activations.append(act.detach().cpu())
    
# Hook into residual stream at layer 15
model.add_hook("blocks.15.hook_resid_post", hook_fn)

# Forward pass through safety eval dataset
for prompt, label in safety_dataset:
    _ = model(prompt)
    labels.append(label)

# Train probe
X = torch.cat(activations).numpy()
probe = LogisticRegression().fit(X, labels)
wandb.log({"probe_accuracy": probe.score(X, labels)})
```

---

### Scenario 4: Activation Steering & Causal Intervention

**Objective:** Identify neurons/heads responsible for safety behavior and test causal effects of modifying them

**Complexity:** High | **Timeline:** 4-8 weeks | **Compute:** A100+ sustained

**Tech Stack Subset:**
```
Model & Inference:
  - Transformers
  - Hugging Face Hub
  
Interpretability:
  - TransformerLens (primary activation analysis)
  - Nnsight (causal intervention)
  
Mechanistic Analysis:
  - Custom analysis scripts (feature correlation, ablation)
  
Experiment Tracking:
  - Weights & Biases
  - DVC (version model checkpoints from intervention experiments)
  
Development:
  - VS Code (remote SSH to cloud GPU)
  - Jupyter (hypothesis testing and visualization)
  
Infrastructure:
  - Cloud GPU (A100+, sustained)
  - Persistent volume
  - Docker container with env pinned
```

**Workflow:**
1. Use TransformerLens to identify candidate neurons/heads
2. Design intervention hypothesis (e.g., "suppress this neuron → model refuses more often")
3. Use Nnsight or TransformerLens patching to test hypothesis
4. Measure effect on model behavior via Inspect eval
5. Document findings and effect sizes
6. Iterate on mechanistic understanding

**Cost Estimate:** $500-1500 (50-150 GPU hours)

**Example Implementation:**
```python
# causal_steering.py
from transformer_lens import HookedTransformer
from nnsight import LanguageModel

model = HookedTransformer.from_pretrained("llama-2-13b")

# Hypothesis: specific neurons encode "deception"
# Test by ablating and measuring behavior change

def ablate_neurons(model, neuron_ids, input_ids):
    def ablation_hook(act):
        act[:, :, neuron_ids] = 0
        return act
    
    with model.hooks([(f"blocks.{layer}.mlp.hook_post", ablation_hook)
                      for layer in range(24)]):
        output = model(input_ids)
    return output

# Run eval before and after ablation
baseline_results = run_eval(model, dataset)
ablated_results = run_eval_with_hook(model, dataset, ablate_neurons)

effect_size = measure_behavior_change(baseline_results, ablated_results)
wandb.log({"ablation_effect": effect_size})
```

---

### Scenario 5: Sparse Autoencoders & Feature Decomposition

**Objective:** Train SAEs to discover interpretable features in model activations; understand feature interference with safety

**Complexity:** High | **Timeline:** 6-12 weeks | **Compute:** A100+ sustained multi-week training

**Tech Stack Subset:**
```
Model & Inference:
  - Transformers
  - Hugging Face Hub
  - vLLM (efficient activation collection)
  
Interpretability:
  - SAE Lens (SAE training & analysis)
  - TransformerLens (activation collection for SAE training data)
  - Custom analysis scripts (feature correlation with safety labels)
  
Fine-Tuning (optional; if building safety interventions from SAE features):
  - PEFT (LoRA)
  - Hydra (experiment config)
  
Experiment Tracking:
  - Weights & Biases (SAE loss curves, feature interpretability scores)
  - DVC (version trained SAE checkpoints)
  
Development:
  - VS Code (remote SSH)
  - Jupyter (feature analysis notebooks)
  
Infrastructure:
  - Cloud GPU (A100+, sustained 2-4 weeks)
  - Persistent volume (large; activation dataset storage)
  - Docker (reproducible SAE training env)
```

**Workflow:**
1. Collect activations from model on large dataset via TransformerLens
2. Train SAE on collected activations (SAE Lens)
3. Analyze learned features: which correlate with safety behavior?
4. Measure feature interpretability (does feature correspond to human concept?)
5. Test feature importance via ablation or correlation analysis
6. (Optional) Use findings to guide fine-tuning for safety improvements

**Cost Estimate:** $1500-3000 (100-200 GPU hours for SAE training + analysis)

**Example Implementation:**
```python
# sae_training.py
from sae_lens import SAE, SAETrainer
from transformer_lens import HookedTransformer
import wandb

# 1. Collect activation dataset
model = HookedTransformer.from_pretrained("llama-2-7b")
activations = collect_activations(model, dataset, layer=15)  # (N, d_hidden)

# 2. Train SAE
sae = SAE(d_in=4096, d_out=16384, sparsity_target=50)
trainer = SAETrainer(
    sae=sae,
    activation_dim=4096,
    dict_size=16384,
    batch_size=256,
    lr=1e-3
)
trainer.train(activations, num_epochs=10, log_to_wandb=True)

# 3. Analyze learned features
features = sae.decode(torch.eye(16384))  # Reconstruct each feature
interpretability_scores = score_feature_interpretability(features, safety_labels)

wandb.log({
    "avg_interpretability": interpretability_scores.mean(),
    "top_safety_features": top_k_features(interpretability_scores, k=10)
})

# 4. Feature importance via ablation
for feature_id in top_safety_features:
    model_behavior_delta = ablate_sae_feature(model, sae, feature_id, dataset)
    wandb.log({f"feature_{feature_id}_importance": model_behavior_delta})
```

---

### Scenario 6: RLHF & Fine-Tuning for Safety

**Objective:** Fine-tune models using preference learning and reinforcement learning for improved safety alignment

**Complexity:** Very High | **Timeline:** 8-16 weeks | **Compute:** Multi-GPU sustained

**Tech Stack Subset:**
```
Model & Inference:
  - Transformers
  - Hugging Face Hub
  
Fine-Tuning & RL:
  - TRLX (RLHF pipeline)
  - PEFT (if combining with LoRA)
  - Accelerate (multi-GPU training)
  - bitsandbytes (quantized training if needed)
  
Evaluation:
  - Inspect (safety eval post fine-tuning)
  - Custom scripts (preference consistency checks)
  
Experiment Tracking:
  - Weights & Biases (training curves, eval metrics)
  - DVC (version model checkpoints)
  - Hydra (config management for RL hyperparameters)
  
Development:
  - VS Code (remote SSH to multi-GPU cloud)
  - Jupyter (training monitoring)
  
Infrastructure:
  - Cloud GPU (2-4 x A100, sustained 4-8 weeks)
  - Persistent volume (preference data, checkpoints)
  - Docker (reproducible training env)
```

**Workflow:**
1. Collect preference data: (prompt, safe_response, unsafe_response) triplets
2. Train reward model on preference data
3. Run RLHF using TRLX: optimize base model using reward model signals
4. Evaluate fine-tuned model on safety benchmarks
5. Compare against baseline and iterate on reward signal design

**Cost Estimate:** $3000-8000 (200-400 GPU hours multi-GPU)

**Example Implementation:**
```python
# rlhf_training.py
from trlx.trainer import AcceleratePPOTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
import wandb

# 1. Load base model
model = AutoModelForCausalLM.from_pretrained("meta-llama/Llama-2-7b")
tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-2-7b")

# 2. Define reward model (trained on preference data)
reward_model = train_reward_model(preference_dataset)

# 3. Define reward function for RLHF
def reward_fn(samples, **kwargs):
    return reward_model(samples)

# 4. Configure and run PPO training
trainer = AcceleratePPOTrainer(
    model=model,
    reward_fn=reward_fn,
    train_dataset=prompt_dataset,
    learning_rate=1e-5,
    batch_size=32,
    ppo_epochs=4,
    log_to_wandb=True
)

trainer.train(num_steps=5000)

# 5. Evaluate fine-tuned model
eval_results = run_eval(trainer.model, safety_benchmark)
wandb.log({"post_rlhf_safety_score": eval_results})
```

---

### Scenario 7: Interpretability-Guided Fine-Tuning

**Objective:** Use mechanistic interpretability findings to inform fine-tuning targets (e.g., strengthen specific features)

**Complexity:** Very High | **Timeline:** 12-20 weeks | **Compute:** Multi-GPU sustained, substantial exploration

**Tech Stack Subset:**
```
Model & Inference:
  - Transformers
  - Hugging Face Hub
  - vLLM (efficient inference for large-scale evals)
  
Interpretability:
  - TransformerLens (feature discovery)
  - SAE Lens (if using SAE-based features)
  - Nnsight (intervention testing)
  
Fine-Tuning:
  - TRLX (if building RL reward from mech insights)
  - PEFT (LoRA for efficient adaptation)
  - Accelerate
  - bitsandbytes
  
Mechanistic Analysis:
  - Custom scripts (feature upweighting targets, loss designs)
  
Evaluation:
  - Inspect (comprehensive safety eval pre/post)
  - Custom analysis (does fine-tuning preserve discovered structure?)
  
Experiment Tracking:
  - Weights & Biases (complete experiment history)
  - DVC (checkpoint versioning)
  - Hydra (config management across many experiment variants)
  
Development:
  - VS Code (remote SSH multi-GPU)
  - Jupyter (mechanistic exploration & fine-tuning validation)
  
Infrastructure:
  - Cloud GPU (2-4 x A100+, sustained 8-16 weeks)
  - Persistent volume (activations, checkpoints, analysis datasets)
  - Docker (strict reproducibility required)
```

**Workflow:**
1. Phase 1: Mechanistic discovery (4-6 weeks)
   - Identify features/neurons important for safety
   - Measure their correlation with desired behavior
   - Understand interference with other capabilities
   
2. Phase 2: Design intervention (2-4 weeks)
   - Define fine-tuning target (e.g., "upweight safety feature X")
   - Design loss functions or reward signals incorporating mech insights
   - Plan validation strategy
   
3. Phase 3: Fine-tuning & validation (4-6 weeks)
   - Train adapted model with mechanistically-informed objective
   - Monitor: does discovered structure persist?
   - Evaluate safety improvements and capability preservation

**Cost Estimate:** $5000-12000 (300-600 GPU hours exploration + training)

**Example Implementation:**
```python
# mech_guided_finetuning.py
from transformer_lens import HookedTransformer
from sae_lens import SAE
import torch
from torch.optim import Adam

# Phase 1: Discover safety-relevant features via SAE
model = HookedTransformer.from_pretrained("llama-2-7b")
sae = load_trained_sae("safety_sae_layer_15.pt")
safety_features = identify_safety_features(sae, safety_dataset)

# Phase 2: Design mechanically-informed loss
def mech_guided_loss(logits, labels, model_activations, sae):
    """Loss that encourages upweighting of safety features"""
    # Standard language modeling loss
    lm_loss = cross_entropy(logits, labels)
    
    # Mechanistic regularization: strengthen safety features
    reconstructed_acts = sae.decode(sae.encode(model_activations))
    safety_feature_activations = reconstructed_acts[:, safety_features]
    feature_strength_loss = -safety_feature_activations.mean()  # Maximize
    
    return lm_loss + 0.1 * feature_strength_loss

# Phase 3: Fine-tune with mechanistic objective
optimizer = Adam(model.parameters(), lr=1e-5)
for batch in train_dataloader:
    # Extract activations
    acts = model(batch["input_ids"], output_hidden_states=True)
    
    # Compute mechanically-guided loss
    loss = mech_guided_loss(acts.logits, batch["labels"], acts.hidden_states[-1], sae)
    
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    wandb.log({
        "lm_loss": loss,
        "safety_feature_strength": acts.hidden_states[-1][:, safety_features].mean()
    })
```

---

## Part 3: Tech Stack Comparison Table

| Scenario | Core Tools | Compute | Timeline | Cost | Skill Level |
|----------|-----------|---------|----------|------|-------------|
| **1. Benchmark Execution** | Inspect, OpenRouter | None/API | Hours | $5-50 | Beginner |
| **2. Custom Evals** | Inspect, OpenRouter/small GPU | None/API | Weeks | $20-100 | Beginner |
| **3. Activation Probing** | Inspect, TransformerLens, Scikit-learn | A100 | 2-4 weeks | $200-400 | Intermediate |
| **4. Causal Steering** | TransformerLens, Nnsight, Inspect | A100+ | 4-8 weeks | $500-1500 | Advanced |
| **5. SAE Training** | SAE Lens, TransformerLens | A100+ sustained | 6-12 weeks | $1500-3000 | Advanced |
| **6. RLHF Fine-tuning** | TRLX, PEFT, Accelerate | Multi-GPU | 8-16 weeks | $3000-8000 | Advanced |
| **7. Mech-Guided FT** | All mechanistic + all fine-tuning | Multi-GPU sustained | 12-20 weeks | $5000-12000 | Expert |

---

## Part 4: Recommended Implementation Path

### Phase 1: Foundation Setup (Week 1-2)

**Objectives:** Get infrastructure running, validate tool chain

**Activities:**
1. Set up GitHub repository with standard structure
2. Configure Cursor locally + VS Code remote SSH access to cloud GPU
3. Create Docker image with base dependencies (PyTorch, Transformers, etc.)
4. Deploy persistent volume on cloud provider
5. Create W&B workspace and project

**Quick Win:** Run Scenario 1 (benchmark on OpenRouter) to validate end-to-end pipeline

**Compute:** None (OpenRouter API only)

### Phase 2: Evaluation Fundamentals (Week 3-6)

**Objectives:** Build custom evaluation capability, understand model behavior

**Activities:**
1. Design 3-5 custom safety evaluations (Scenario 2)
2. Run across 5-10 models via OpenRouter
3. Analyze results and iterate eval design
4. Document what you learn about model behavior

**Decision Point:** Which interpretability direction interests you most?
- Features? → Move to Scenario 5 (SAE)
- Specific neurons? → Move to Scenario 4 (Steering)
- Both? → Start with Scenario 3 (Probing)

**Compute:** $50-150 (OpenRouter)

### Phase 3: Early Interpretability Work (Week 7-16)

**Objectives:** Understand model internals at chosen level; discover initial findings

**Activities:**
1. Start with Scenario 3 (Activation Probing) - lowest barrier to entry
2. Or jump to Scenario 5 (SAE) if resources permit
3. Document surprising findings
4. Test causal hypotheses (light Scenario 4 work)

**Compute:** $300-1000 (A100 time on cloud GPU)

### Phase 4: Scale or Pivot (Week 17+)

**Decision Branch:**
- **Evaluation-focused:** Deepen Scenarios 2-3, scale evaluation suite
- **Mechanistic-focused:** Move toward Scenarios 5-7, combine findings with fine-tuning
- **Intervention-focused:** Move to Scenario 6 (RLHF) using evaluation/mech insights

**Compute:** Scales with direction; budget $1000-5000/month for sustained work

---

## Part 5: Cost Breakdown & Budgeting

### Monthly Estimated Costs (by activity level)

**Light Activity (Evaluation focus):**
- OpenRouter API: $100-300/month
- Cloud GPU (occasional): $200-400/month
- Storage & misc: $50/month
- **Total: $350-750/month**

**Medium Activity (Mixed eval + light interp):**
- OpenRouter API: $200-400/month
- Cloud GPU (A100, 20-30 hrs/week): $800-1200/month
- Storage & W&B Pro: $150/month
- **Total: $1150-1750/month**

**Heavy Activity (Serious mechanistic work):**
- OpenRouter API: $200-300/month
- Cloud GPU (A100+ multi-week runs): $2000-3000/month
- Storage & W&B Pro: $200/month
- Docker/VPN/misc: $100/month
- **Total: $2500-3600/month**

### One-Time Setup Costs
- Local development machine: $1000-2000 (amortized)
- Initial training on tools/setup: ~40 hours (your time)

---

## Part 6: Critical Success Factors

### Technical
1. **Reproducibility:** Pin all dependency versions; use Docker religiously
2. **Experiment tracking:** Log everything to W&B; never lose results
3. **Code organization:** Structure repo to support progressive complexity
4. **Documentation:** Record methodology and surprising findings as you go

### Infrastructure
1. **Persistent storage:** Don't lose model checkpoints or datasets on instance termination
2. **Backup strategy:** Version important results to DVC or cloud storage
3. **Cost control:** Monitor cloud GPU usage; set alerts for runaway spending
4. **Automation:** Script repetitive tasks (data collection, eval runs)

### Research
1. **Clear hypotheses:** Before each experiment, state what you expect
2. **Iteration speed:** Prefer fast, cheap experiments to large, slow ones
3. **Documentation:** Keep research notes; mechanistic interp findings often gel months later
4. **Collaboration:** Design evals and findings to be interpretable to others

---

## Part 7: Dependency Versions & Environment

### Python Environment (pinned versions)
```
python==3.10.12
torch==2.1.0
transformers==4.36.0
inspect-ai==0.0.29
transformer-lens==1.15.0
sae-lens==0.3.0
nnsight==0.1.0
peft==0.7.0
trlx==0.7.4
pydantic==2.5.0
wandb==0.16.0
```

### Docker Base Image
```dockerfile
FROM nvidia/cuda:12.1-devel-ubuntu22.04
# ... dependencies installed as above
```

### Key Configuration Files
- `.gitignore`: Exclude checkpoints, cache, logs
- `requirements.txt`: Pinned dependencies
- `Dockerfile`: Reproducible environment
- `.env.example`: Cloud credentials template (don't commit secrets)
- `config/`: Hydra configs for experiments

---

## Part 8: Team & Collaboration

### Recommended Team Structure
- **1 researcher:** Leads interpretability/evaluation work
- **1 engineer (optional):** Manages infrastructure, reproducibility, scaling
- **Advisor/reviewer:** External validation of findings

### Knowledge Transfer
- Weekly research syncs with documented hypotheses and results
- Shared W&B workspace for real-time experiment monitoring
- GitHub repo as source of truth for methodology and findings
- Mechanistic interp findings documented in public format (e.g., Distill-style posts)

---

## Conclusion

This stack provides a comprehensive foundation for technical AI safety research spanning from standardized benchmarking to cutting-edge mechanistic interpretability work. Start with Scenario 1-2 (weeks 1-6), validate your infrastructure, then progress to deeper interpretability work based on findings and interests.

**Key Success Metric:** By week 6, you should have completed 5+ custom safety evaluations and documented unexpected model behaviors. By week 16, you should have discovered at least one interpretable safety-relevant feature in your target model.

**Next Steps:**
1. Review this proposal with your team
2. Select Phase 1 activities and timeline
3. Set up GitHub repo and development environment
4. Run first OpenRouter benchmark experiment
5. Schedule weekly sync to review findings and adjust direction

---

**Document Version:** 1.0  
**Last Updated:** July 2026  
**Author:** [Your Name/Team]
