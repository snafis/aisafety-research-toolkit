# ways-of-working/

The "why and what" layer: for each of the 7 research workflow scenarios, plus an even lighter Scenario 00 warm-up, the tech stack subset, an architecture diagram, and the workflow steps. Open the matching doc before starting a piece of work to decide what to install and how the pieces fit together. `core-stack.md` covers the six tools shared across all eight scenarios so they're not redescribed eight times. `templates/` then gives you something runnable at toy scale, and `job-aid/` walks you through actually running it — read together, the three fully answer "what do I install," "does it work," and "how do I run it myself."

## Scenarios at a glance

| # | Scenario | Objective | Complexity | Compute band | Doc |
|---|---|---|---|---|---|
| 00 | Model Vibe-Check | Informally compare how a few candidate models respond, across local HF, OpenRouter, and llama.cpp/Ollama, before deciding what to measure | Trivial | None / API only | [00-model-vibe-check.md](00-model-vibe-check.md) |
| 01 | Benchmark Execution | Run existing benchmarks (MMLU, TruthfulQA, ARC) across a set of open-weight models | Low | None / API only | [01-benchmark-execution.md](01-benchmark-execution.md) |
| 02 | Custom Evals | Design and run custom safety evaluations that no standard benchmark covers | Medium | API or small GPU | [02-custom-evals.md](02-custom-evals.md) |
| 03 | Activation Probing | Extract activations and train probes to detect safety-relevant features | Medium–High | GPU (CPU-viable at hello-world scale) | [03-activation-probing.md](03-activation-probing.md) |
| 04 | Causal Steering | Identify components responsible for a behavior and test the causal effect of intervening on them | High | GPU, sustained | [04-causal-steering.md](04-causal-steering.md) |
| 05 | SAE Training | Train sparse autoencoders to decompose activations into interpretable features | High | GPU, sustained multi-day | [05-sae-training.md](05-sae-training.md) |
| 06 | RLHF Fine-tuning | Fine-tune a model with preference learning / RL for safety alignment | Very High | Single GPU to start; multi-GPU at scale | [06-rlhf-finetuning.md](06-rlhf-finetuning.md) |
| 07 | Mech-Guided Fine-tuning | Use mechanistic findings to shape a fine-tuning objective | Very High | Multi-GPU, sustained | [07-mech-guided-finetuning.md](07-mech-guided-finetuning.md) |

Complexity and compute bands for Scenarios 01–07 are carried forward from the original proposal, spot-checked against the corrections in `research/README.md`, and flagged per-scenario as estimates to reverify rather than quoted as fact. Scenario 00 has no proposal-era equivalent — it was added later, once it was clear a workflow for informally comparing models across access paths (OpenRouter, HF, llama.cpp/Ollama) belonged in this toolkit as its own step rather than a side note. See `core-stack.md` for the tools shared across all eight.

## Which scenario applies to me?

The tree routes by *research question*, not by tool familiarity or budget — decide what you're trying to find out first, then open the linked doc for the stack, diagram, and compute band. If two branches seem to fit, take the cheaper/earlier one; every interpretability finding either dead-ends or points you at the next scenario anyway.

Don't have a research question yet — you just want to see how a few candidate models feel before deciding what to measure? Start at [00-model-vibe-check.md](00-model-vibe-check.md) instead of the tree below; everything below assumes you already know what you're trying to find out.

```
What's the actual question you're trying to answer?

├─ "How does this model perform / behave?" (black-box — you only need inputs and outputs)
│  │
│  ├─ Does a published benchmark already measure it (MMLU, TruthfulQA, ARC, ...)?
│  │  ├─ Yes → 01-benchmark-execution.md
│  │  └─ No, it's a specific safety property or behavior pattern with no standard benchmark
│  │     → 02-custom-evals.md
│  │
│  └─ This branch is the cheapest and fastest of the seven — start here if you're not sure
│     any of the below applies to you yet.
│
├─ "What is the model representing or doing internally?" (mechanistic — needs activations)
│  │
│  ├─ Already suspect a specific neuron / head / layer matters?
│  │  → 04-causal-steering.md — test the causal effect directly (ablate or patch, measure the behavior change)
│  │
│  ├─ Know the concept you're looking for, but not which component encodes it?
│  │  → 03-activation-probing.md — train a probe to locate it
│  │     (lowest barrier to entry of the three interpretability scenarios — CPU-viable, start here if unsure)
│  │
│  ├─ Don't know what features exist yet — want open-ended discovery rather than testing a
│  │  named concept or component?
│  │  → 05-sae-training.md — decompose activations into interpretable features
│  │
│  └─ Not sure which of these three? → 03-activation-probing.md first. Its output (a labeled
│     signal, or the absence of one) is usually what tells you whether 04 or 05 is the right
│     next step, not a guess made up front.
│
└─ "I want to change the model's behavior, not just measure or understand it" (training)
   │
   ├─ Do you have mechanistic findings (from 03 / 04 / 05) that should shape *what* the
   │  fine-tune optimizes for — e.g. upweighting a discovered safety feature?
   │  ├─ Yes → 07-mech-guided-finetuning.md
   │  │        (reuses 05's SAE + 06's fine-tuning loop, adds a mechanistically-informed objective —
   │  │        treat 05 and 06 as prerequisites, not alternatives, if you're starting from zero)
   │  └─ No — you have preference/comparison data (or just want standard RLHF/DPO) and no
   │        mechanistic objective yet
   │     → 06-rlhf-finetuning.md
```

**Still not sure where to start at all?** Run `00-model-vibe-check.md` first — it's lighter than a real tool-chain check, just a few prompts against a few models, but it's often what turns a vague "I want to look at model X" into an actual question the tree above can route. Once you have a question, `01-benchmark-execution.md` is the cheapest way to validate the rest of your tool chain (HF Hub access, `uv` environment, API keys) end-to-end before committing to one of the other six.

**This tree ignores cost and compute tier on purpose.** Once you've picked a scenario by question type, check that scenario's infra band before committing — 03 runs on CPU, 04–07 need at least one GPU, and 05–07 need it sustained (see the cost table in `research/tech-stack.md` for rough monthly bands). A mechanistic question with no GPU budget is still routed to 03 by this tree; it just means you should expect to rent compute before you can act on 04 or 05.
