# 04 — Causal Steering

## Objective

Identify a specific component — a neuron, head, or layer — suspected to drive a behavior, and test its causal effect directly by intervening on it (ablation or activation patching), rather than relying on correlation alone.

## Complexity / timeline / compute band

**Complexity:** High · **Timeline:** 4–8 weeks · **Compute:** A100+, sustained

## Tech stack subset

Beyond the shared tools in `core-stack.md`:

| Tool | Purpose | Notes |
|---|---|---|
| **TransformerLens** | Identify candidate components, simple ablations | Primary tool for the exploratory phase. |
| **nnsight** | Causal intervention and patching | Higher-level interface for intervention/patching; supports remote execution on larger models via NDIF when the model doesn't fit locally. |
| **nnterp** (optional) | Consistent interface across model families | Useful once you're testing the same intervention on Llama, Mistral, Qwen, etc., not just one architecture. |
| **DVC** | Version intervention configs and checkpoints | Ablation/patching experiments produce a lot of small variants worth tracking individually. |
| **Inspect** | Measure the behavioral effect | Re-used from Scenarios 1–2: run the same eval before and after the intervention. |

## Architecture diagram

```mermaid
%% Scenario 04 — Causal Steering
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart LR
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333

    HYP["Candidate component<br/>neuron / head / layer"]:::standard
    INT["TransformerLens or nnsight<br/>ablate or patch"]:::emphasis
    EVAL["Inspect<br/>behavior eval, before vs after"]:::emphasis
    EFFECT["Effect size"]:::standard
    TRACK["W&B + DVC"]:::standard

    HYP --> INT --> EVAL --> EFFECT --> TRACK
```

## Workflow steps

1. Form a specific, falsifiable hypothesis about a component — e.g. "ablating this MLP neuron reduces refusal rate." Often sourced from Scenario 3's probing results, sometimes from a fresh reading of attention patterns.
2. Implement the intervention via TransformerLens or nnsight: ablation (zero it out) or activation patching (swap in an activation from a different run).
3. Run the same behavioral eval (Inspect) on the model before and after the intervention.
4. Measure the effect size against a held-out set of prompts, not just the ones that motivated the hypothesis.
5. Version the intervention config and any checkpoints with DVC; log the effect size to W&B.
6. Iterate — most hypotheses are wrong or partial. Document what you tried, not just what worked.

## Infra requirements & cost band

A100+, sustained (50–150 GPU hours). Rough estimate carried from the original proposal: **$500–1500**. Treat as a starting estimate to reverify, not a quote.
