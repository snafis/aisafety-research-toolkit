# AI Safety Research Starter Repositories

Full project starters to fork/clone as a foundation, rather than individual libraries (those are in `research/tooling-directory.md`). Statuses re-verified against the GitHub API on 2026-07-22, with one exception: jr-brown/research-scaffold was added and verified 2026-07-23.

---

## Tier 1: Comprehensive Safety Research Starters

### safety-examples (official safety-research template)
**Repository:** https://github.com/safety-research/safety-examples
**License:** MIT · **Status:** Active (last push Nov 2025) · **Maintainers:** John Hughes and the `safety-research` org

Official template repo for starting a new AI safety project — designed to be forked and to pull in shared infrastructure via the `safety-tooling` submodule.

**What it provides:** pre-configured `safety-tooling` submodule, example scripts across research domains, pre-commit hooks, `.env` setup for API keys.

**When to use:** starting an eval- or red-teaming-focused project; part of a collaborative cohort sharing infrastructure (this template grew out of Ethan Perez's research group).

```bash
git clone https://github.com/YOUR_FORK/safety-examples.git
cd safety-examples
git submodule update --init --recursive
uv venv --python=python3.11 && source .venv/bin/activate
uv pip install -e safety-tooling
uv pip install -r requirements_dev.txt
cat > .env << EOF
OPENAI_API_KEY=<your-key>
ANTHROPIC_API_KEY=<your-key>
EOF
python -m examples.experiment_1
```

### evals_template (JPL Hughes)
**Repository:** https://github.com/jplhughes/evals_template
**Stars:** 7 · **License:** MIT · **Status: stale** — no commits since July 2024. Still usable as a reference for the Hydra + caching pattern, but expect some drift against current library versions before relying on it directly.

Purpose-built for LLM evaluation projects: inference API with caching, Hydra config management, multi-model support, prompt templating, cost tracking.

**When to choose over safety-examples:** narrower scope (evaluation only, not broader research infra), prefer Hydra's config-override system, want a smaller codebase.

```bash
git clone https://github.com/jplhughes/evals_template.git
cd evals_template
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make hooks
touch SECRETS && echo OPENAI_API_KEY=<key> >> SECRETS
python3 -m evals.run ++exp_dir=exp/test_run1
```

---

## Tier 2: Specialized Starter Repositories

### interpretability-starter (Apart Research)
**Repository:** https://github.com/apartresearch/interpretability-starter
**Status: stale** — no commits since July 2023. Useful as a curated resource guide and set of links, not as something to expect an up-to-date `pip install` from.

Less a template to fork, more a pointer to other templates and papers: TransformerLens starters, SAE analysis templates, circuit-discovery examples, ideas from an AISI hackathon.

**How to use:** treat as a reading list — pick a linked resource and adapt it, don't clone this repo expecting a working scaffold.

### cjackett/ai-safety (worked example)
**Repository:** https://github.com/cjackett/ai-safety
**Status:** Active

A comprehensive, hands-on 12-experiment portfolio project covering behavioral alignment testing, jailbreak evaluation, multimodal safety, and induction-head analysis with TransformerLens. Not meant to be forked directly — study the code structure and methodology, then adapt for your own project. See `research/tooling-directory.md` for a note on how to weigh its popularity (it's a solo project, small star count) against the genuine quality of its worked examples.

### jr-brown/research-scaffold (worked example)
**Repository:** https://github.com/jr-brown/research-scaffold
**Status:** Active

A personal YAML-driven experiment runner wiring together three tools this toolkit documents separately: config composition/grid search (in the spirit of Hydra), W&B sweep launching, and SkyPilot remote execution (provision a cloud GPU, sync code, pin to a git commit, stream logs back, auto-teardown). Its example `sky_config.yaml` targets vast.ai (`infra: vast`), the same default provider this toolkit recommends for short, cheap training runs. Not meant to be forked directly — small, solo project (see `research/tooling-directory.md`'s SkyPilot entry for the star count) — but a genuine worked example of the provision → run → sync → teardown loop `ways-of-working/core-stack.md` otherwise describes only in prose.

---

## Tier 3: Supporting Infrastructure

### safety-tooling
**Repository:** https://github.com/safety-research/safety-tooling
**Stars:** ~130 · **Status:** Active (last push May 2025)

Core shared library: unified LLM inference API (OpenAI, Anthropic, Google, HuggingFace), caching (Redis or filesystem), rate-limit management, fine-tuning infra, usage tracking, human-labeling framework. Designed to be used as a submodule in `safety-examples` or pip-installed standalone.

```bash
pip install git+https://github.com/safety-research/safety-tooling.git
```

---

## Comparison

| Template | Focus | Setup time | Notes |
|---|---|---|---|
| **safety-examples** | Broad safety research | 15 min | Official template; community-shared infra via submodule |
| **evals_template** | LLM evaluation only | 10 min | Stale since Jul 2024; Hydra-based, batteries-included |
| **interpretability-starter** | Mechanistic interp | N/A | Stale since Jul 2023; resource guide, not a template |
| **cjackett/ai-safety** | Integrated workflows | Study mode | Reference implementation, not meant to be forked |
| **jr-brown/research-scaffold** | Config + remote-exec pattern | Study mode | Small/solo; worked example of Hydra-style configs + SkyPilot + W&B wired together |
| **safety-tooling** | Core infrastructure | N/A | Used by safety-examples; shared inference/caching layer |

## Decision tree

```
Are you starting a new project?
├─ Yes
│  ├─ Focus primarily on evaluation?
│  │  ├─ Yes → evals_template (accept some staleness) or build fresh from templates/01-benchmark-execution/
│  │  └─ No  → safety-examples
│  └─ Working with a collaborative research cohort?
│     ├─ Yes → safety-examples (as submodule)
│     └─ No  → evals_template or start fresh
│
└─ No (learning/exploring)
   ├─ Interested in mechanistic interp?      → interpretability-starter's links, or ARENA tutorials directly
   ├─ Want a complete workflow example?      → cjackett/ai-safety (study, don't fork)
   ├─ Want config + SkyPilot remote-exec wired together? → jr-brown/research-scaffold (study, don't fork)
   └─ Building on existing research code?    → add safety-tooling as a submodule
```

## Submodule management (safety-examples pattern)

```bash
# Clone with submodules
git clone --recurse-submodules https://github.com/YOUR_FORK/safety-examples.git

# Or after cloning
git submodule update --init --recursive

# Update submodule to latest
cd safety-tooling && git pull origin main && cd ..
git add safety-tooling && git commit -m "Update safety-tooling submodule"
```

## See also

- `research/tooling-directory.md` — individual libraries by domain
- `templates/` — this toolkit's own minimal hello-world examples, one per workflow scenario, built specifically to be cheap and fast to run rather than comprehensive

---

*Consolidated and corrected from the original `starter_repos_templates.md` (preserved unedited in `research/originals/`). Corrections applied: `evals_template` and `interpretability-starter` re-labeled from "Active" to "stale" based on last-push dates; framing softened on `cjackett/ai-safety` to reflect it's a solo project rather than a community-standard reference.*
