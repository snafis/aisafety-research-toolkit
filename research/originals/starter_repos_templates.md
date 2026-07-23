# AI Safety Research Starter Repositories

Complete guide to project starter templates and example repositories designed to be cloned/forked as a foundation for AI safety research. These are integrated, opinionated project structures that combine multiple tools and best practices.

---

## Tier 1: Comprehensive Safety Research Starters

### safety-examples (Official Safety Research Template)
**Repository:** https://github.com/safety-research/safety-examples  
**Status:** Active (Jan 2025)  
**License:** MIT  
**Maintainers:** John Hughes, safety-research organization  

**Purpose:** Official template repository for starting new AI safety projects. Designed to be forked at the beginning of a project and includes examples of using shared safety-tooling infrastructure.

**What It Provides:**
- Pre-configured submodule setup for `safety-tooling`
- Example scripts for common safety research workflows
- Experiment structure with lightweight script wrappers
- Pre-commit hooks configured
- .env setup for API keys
- Examples across multiple research domains (adversarial robustness, LLM evals, etc.)

**Philosophy:**
- Core code lives in `examples/` directory
- Lightweight scripts in `experiments/<exp_name>/` call core code
- Easy submodule management for staying synced with safety-tooling updates
- Designed for quick team onboarding

**Directory Structure:**
```
safety-examples/
├── safety-tooling/        # Submodule (shared across team)
├── examples/              # Core project code
│   ├── experiment_1/
│   ├── experiment_2/
│   └── __init__.py
├── experiments/           # Lightweight scripts calling examples/
│   ├── exp_1_run.py
│   └── exp_2_run.py
├── .env                   # Your API keys
├── Makefile
└── pyproject.toml
```

**Quick Start:**
```bash
# Fork the repo
git clone https://github.com/YOUR_FORK/safety-examples.git
cd safety-examples

# Initialize submodule
git submodule update --init --recursive

# Set up environment
uv venv --python=python3.11
source .venv/bin/activate
uv pip install -e safety-tooling
uv pip install -r requirements_dev.txt

# Create .env
echo "OPENAI_API_KEY=..." > .env
echo "ANTHROPIC_API_KEY=..." >> .env

# Run an example
python -m examples.experiment_1
```

**When to Use:**
- Starting a new project with evaluation or red-teaming focus
- Part of Ethan Perez's research cohort or similar collaborative group
- Want shared infrastructure with team members
- Scenario 1-2 (benchmarking, custom evaluations)

**Citation:**
```
@misc{safety_examples_2025,
  author = {John Hughes and safety-research},
  title = {safety-research/safety-examples: v1.0.0},
  year = {2025},
  publisher = {Zenodo},
  doi = {10.5281/zenodo.15363605}
}
```

---

### evals_template (JPL Hughes - LLM Evals)
**Repository:** https://github.com/jplhughes/evals_template  
**Stars:** 7  
**Status:** Active  
**License:** MIT  

**Purpose:** Purpose-built template specifically for LLM evaluation projects. Focus on inference API, caching, and experiment management via Hydra configuration.

**What It Provides:**
- Ready-to-run eval framework with caching
- Hydra configuration management for easy experiment overrides
- Multi-model inference (OpenAI, Anthropic)
- Prompt templating system
- Fine-tuning infrastructure (OpenAI API)
- W&B integration for tracking
- Usage tracking for API cost management

**Directory Structure:**
```
evals_template/
├── evals/
│   ├── run.py              # Main evaluation script
│   ├── conf/               # Hydra configs
│   │   ├── config.yaml
│   │   ├── prompt/         # Prompt configs
│   │   │   ├── zero_shot.yaml
│   │   │   └── cot.yaml
│   │   └── language_model/ # Model configs
│   │       ├── gpt-4.yaml
│   │       └── claude.yaml
│   ├── apis/
│   │   ├── inference.py
│   │   ├── finetuning.py
│   │   └── usage.py
│   ├── data_models.py
│   └── load.py             # Dataset loading (MMLU, etc.)
├── scripts/                # Hyperparameter sweep scripts
├── tests/
├── SECRETS                 # Your API keys
└── requirements.txt
```

**Key Features:**
- **Hydra Configuration:** Override any config via CLI with `++` syntax
- **Caching:** Automatic caching in `$exp_dir/cache` prevents API waste
- **Prompt History:** Timestamped prompt logs in `$exp_dir/prompt_history` for debugging
- **Rate Limiting:** Configurable `anthropic_num_threads` and `openai_fraction_rate_limit`
- **Cost Tracking:** Running total of costs and timing for OpenAI models
- **Prompt Templating:** Jinja2 support for dynamic prompts
- **Multi-Org Support:** Manage multiple OpenAI/Anthropic organizations

**Quick Start:**
```bash
# Clone
git clone https://github.com/jplhughes/evals_template.git
cd evals_template

# Setup
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make hooks

# Create secrets
touch SECRETS
echo OPENAI_API_KEY=<key> >> SECRETS
echo ANTHROPIC_API_KEY=<key> >> SECRETS

# Run benchmark
python3 -m evals.run ++exp_dir=exp/test_run1

# Run with custom model & limit
python3 -m evals.run ++exp_dir=exp/test_run2 ++limit=5 \
  ++language_model.model=gpt-3.5-turbo ++reset=true

# Custom prompt
python3 -m evals.run ++exp_dir=exp/test_run3 prompt=cot

# Custom model config
python3 -m evals.run ++exp_dir=exp/test_run4 \
  ++language_model=gpt-4-temp-0.8
```

**Best For:**
- Scenarios 1-2 (benchmark execution, custom evaluations)
- Rapid iteration on evaluation logic
- Testing multiple models systematically
- Tracking API costs and latencies
- Teams running evaluation campaigns

**When to Choose This vs. safety-examples:**
- Primary focus is evaluation, not broader research infrastructure
- Prefer Hydra configuration system
- Want batteries-included eval framework
- Smaller, more focused codebase

---

## Tier 2: Specialized Starter Repositories

### interpretability-starter (Apart Research)
**Repository:** https://github.com/apartresearch/interpretability-starter  
**Status:** Active  

**Purpose:** Curated collection of starter templates and resources for mechanistic interpretability research. Less of a "clone me" template, more of a "pick what you need" resource guide.

**What It Provides:**
- Links to multiple interpretability project templates
- Curated list of interpretability tools and libraries
- Educational resources and paper summaries
- Ideas for interpretability projects (from AISI hackathon)
- Best practices for getting started

**Includes:**
- TransformerLens starter templates
- SAE analysis templates
- Circuit discovery examples
- Activation analysis notebooks
- Links to Anthropic, Redwood Research interpretability tools

**Best For:**
- Exploratory phase when unsure which interpretability direction to pursue
- Finding reference implementations of specific techniques
- Learning mechanistic interpretability from examples
- Scenario 3-5 (activation analysis, steering, SAE work)

**How to Use:**
Rather than forking, use this as a resource guide. Pick specific templates referenced and adapt them for your project.

---

### CJ Jacket's ai-safety (Complete Example)
**Repository:** https://github.com/cjackett/ai-safety  
**Status:** Active (latest 2025)  

**Purpose:** Comprehensive hands-on guide demonstrating integrated safety evaluation + mechanistic interpretability workflows. Includes 12 structured experiments with full code.

**What It Includes:**
1. Behavioral alignment testing (5 dimensions)
2. Jailbreak adversarial evaluation (4 attack types)
3. Induction head analysis (TransformerLens)
4. Multimodal safety (vision-language models)
5. Red-teaming frameworks
6. Behavioral testing methodologies

**Best For:**
- Learning by example (not a template to fork, but an exemplar)
- Understanding integration of Inspect + TransformerLens
- Reference implementation for Scenarios 2-4
- Techniques overview paper

**How to Use:**
Study the code structure and methodology, then adapt for your own projects. Not meant to be cloned directly.

---

## Tier 3: Supporting Infrastructure

### safety-tooling (Shared Infrastructure Library)
**Repository:** https://github.com/safety-research/safety-tooling  
**Stars:** 130+  
**Status:** Active (May 2025 v1.0.0)  

**Purpose:** Core library providing shared inference, fine-tuning, and utility infrastructure. Designed to be used as a submodule in safety-examples or pip-installed.

**Features:**
- Unified LLM inference API (OpenAI, Anthropic, Google, HuggingFace, etc.)
- Caching with Redis or filesystem
- Rate limit management and concurrency control
- Fine-tuning infrastructure (OpenAI)
- Usage tracking for cost management
- Experiment base class with automatic setup
- Prompt loading with Jinja templating
- Human labeling framework
- Text-to-speech (ElevenLabs)
- Audio/image processing utilities

**When to Use:**
- As submodule in safety-examples (recommended)
- Pip install for integration into other projects
- Sharing code improvements with research team
- Building on top of existing safety research infrastructure

**Installation:**
```bash
# As submodule (recommended)
git clone https://github.com/YOUR_FORK/safety-examples.git
cd safety-examples
git submodule update --init --recursive

# Or pip install
pip install git+https://github.com/safety-research/safety-tooling.git
```

---

### evals_template (Reusable Eval Framework)
**Repository:** https://github.com/jplhughes/evals_template  

Can also be used as a submodule or pip-installed for integration into other projects, similar to safety-tooling.

---

## Comparison Table

| Template | Focus | Scope | Setup Time | Best Scenario | Notes |
|----------|-------|-------|-----------|---|---|
| **safety-examples** | Broad safety research | Evaluation + interp | 15 min | 1-3 | Official template; community sharing |
| **evals_template** | LLM evaluation | Focused evals only | 10 min | 1-2 | Hydra configuration; batteries-included |
| **interpretability-starter** | Mechanistic interp | Resource guide | N/A (pick templates) | 3-5 | Curated resources, not a template |
| **cjackett/ai-safety** | Integrated workflows | Complete example | Study mode | 2-4 | Reference implementation; learn from |
| **safety-tooling** | Core infrastructure | Library/submodule | N/A | All | Used by safety-examples; shared base |

---

## Decision Tree: Which Template to Choose

```
Are you starting a new project?
├─ Yes
│  ├─ Focus primarily on evaluation?
│  │  ├─ Yes → evals_template
│  │  └─ No → safety-examples
│  └─ Working with a research cohort (e.g., Ethan Perez's group)?
│     ├─ Yes → safety-examples (use as submodule)
│     └─ No → evals_template or start fresh
│
└─ No (learning/exploring)
   ├─ Interested in mechanistic interp?
   │  └─ Yes → interpretability-starter (curated resources)
   ├─ Want to see complete workflow examples?
   │  └─ Yes → cjackett/ai-safety (study code)
   └─ Building on existing research codebase?
      └─ Yes → Add safety-tooling as submodule
```

---

## Implementation Patterns

### Pattern 1: Team Using safety-examples (Recommended for Groups)

```
Organization: safety-research
├── safety-tooling/      (shared infrastructure)
├── safety-examples/     (template repo)
├── project-a/           (fork of safety-examples)
├── project-b/           (fork of safety-examples)
└── project-c/           (fork of safety-examples)

Benefits:
- Team members share updates to safety-tooling
- Core methods in submodule; experiments are local
- Easy to onboard new researchers
- Git history clean and manageable
```

**Workflow:**
```bash
# Researcher A improves safety-tooling
cd project-a/safety-tooling
git commit -am "Add new evaluation method"
git push

# Researcher B pulls improvement
cd project-b/safety-tooling
git pull origin main
```

---

### Pattern 2: Independent Researcher Using evals_template

```
Single researcher:
├── evals_project/       (clone of evals_template)
└── Personalize as needed

Benefits:
- Lightweight, focused on evaluation
- No submodule complexity
- Can pip install safety-tooling later if needed
- Standalone reproducibility
```

---

### Pattern 3: Hybrid (safety-examples + Inspection Library)

```
Project structure:
├── safety-examples/              (for core evals)
├── experiments/
│   ├── evals/                   (benchmarking)
│   └── interpretability/        (mechanistic work)
├── safety-tooling/              (submodule)
└── requirements.txt
   ├── transformer-lens
   ├── sae-lens
   └── ... (interp tools)
```

---

## Quick Reference: Getting Started in 30 Minutes

### Option A: safety-examples (Team/Collaborative)

```bash
# 1. Fork safety-examples
# 2. Clone your fork
git clone https://github.com/YOUR_ACCOUNT/safety-examples.git
cd safety-examples

# 3. Initialize submodule (takes most time due to model caches)
git submodule update --init --recursive

# 4. Setup environment
uv venv --python=python3.11 && source .venv/bin/activate
uv pip install -e safety-tooling
uv pip install -r requirements_dev.txt

# 5. Configure secrets
cat > .env << EOF
OPENAI_API_KEY=<your-key>
ANTHROPIC_API_KEY=<your-key>
HF_TOKEN=<your-token>
EOF

# 6. Run an example
python -m examples.hello_world

# → Ready to start your project!
```

### Option B: evals_template (Evaluation-Focused)

```bash
# 1. Fork evals_template
git clone https://github.com/YOUR_ACCOUNT/evals_template.git
cd evals_template

# 2. Setup
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
make hooks

# 3. Configure secrets
cat > SECRETS << EOF
OPENAI_API_KEY=<your-key>
ANTHROPIC_API_KEY=<your-key>
EOF

# 4. Run default eval
python3 -m evals.run ++exp_dir=exp/first_run

# → Ready to customize for your evaluations!
```

---

## Important Notes

### Submodule Management (safety-examples pattern)

Submodules can be tricky. Key commands:

```bash
# Clone with submodules
git clone --recurse-submodules https://github.com/YOUR_FORK/safety-examples.git

# Or after cloning
git submodule update --init --recursive

# Update submodule to latest
cd safety-tooling
git pull origin main
cd ..
git add safety-tooling
git commit -m "Update safety-tooling submodule"

# Revert submodule to previous commit
git reset HEAD~1 safety-tooling
git checkout HEAD -- safety-tooling
```

### Cost Control

Both templates have caching:
- **safety-examples:** Via safety-tooling's InferenceAPI
- **evals_template:** Via cache in `$exp_dir/cache`

Never delete cache between runs of the same experiment.

### Pre-commit Hooks

Both templates include `.pre-commit-config.yaml`. Install with:

```bash
make hooks  # evals_template
# or
pre-commit install  # safety-examples
```

This runs linting, formatting, type checking automatically.

---

## Troubleshooting

### "safety-tooling not found"

**safety-examples:**
```bash
# Ensure submodule is initialized
git submodule update --init --recursive

# Install in editable mode
cd safety-tooling
pip install -e .
cd ..
```

**evals_template:**
```bash
# Ensure you're using uv with evals environment
uv venv --python=python3.11
source .venv/bin/activate
pip install -r requirements.txt
```

### API Keys Not Loading

Both templates look for `.env` file in root. Ensure:
```bash
# File exists and is readable
ls -la .env

# Contains your keys
grep OPENAI_API_KEY .env

# .gitignore excludes it
grep ".env" .gitignore
```

### Hydra Config Not Working (evals_template)

```bash
# Override syntax uses ++ for new keys
python3 -m evals.run ++exp_dir=exp/test ++limit=5

# Reference existing configs in conf/ without ++
python3 -m evals.run prompt=cot language_model=gpt-4
```

---

## Resources & Next Steps

**Official Documentation:**
- safety-tooling: https://github.com/safety-research/safety-tooling (README + examples)
- evals_template: https://github.com/jplhughes/evals_template (README)
- safety-examples: https://github.com/safety-research/safety-examples (README)

**Blog Posts & Guides:**
- "Tips and Code for Empirical Research Workflows" (LessWrong/AF): Context on why these templates exist
- Ethan Perez's research tips: Philosophy behind the setup

**Discord/Communities:**
- Open Source Mechanistic Interpretability Slack: mentioned in SAE Lens docs
- Alignment Forum: discussions on research workflows

---

## Contributing Back

If you improve either template:

**safety-examples workflow:**
1. Make improvement in your fork
2. Push to safety-tooling submodule if it's tooling
3. Submit PR to main repo
4. Share findings with team/community

**evals_template workflow:**
1. Make improvement in your fork
2. Submit PR to jplhughes/evals_template
3. Contribute back to safety-tooling if generalizable

---

## Summary

**Start here:**
- **Team/Collaborative:** Fork safety-examples + use safety-tooling submodule
- **Solo/Evaluation-Focused:** Fork evals_template
- **Learning:** Read cjackett/ai-safety examples + browse interpretability-starter

**Then:**
- Customize configs for your specific research
- Add your evaluation logic
- Log experiments to W&B
- Iterate quickly

All three templates are designed for exactly this: reducing boilerplate so you can focus on the research itself.

---

**Last Updated:** July 2026  
**Most Recent Template Update:** safety-examples v1.0.0 (Jan 2025)
