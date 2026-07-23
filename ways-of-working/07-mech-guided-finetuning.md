# 07 — Mech-Guided Fine-tuning

## Objective

Use mechanistic interpretability findings from Scenarios 3–5 to shape what a fine-tune optimizes for — e.g. explicitly upweighting a discovered safety-relevant SAE feature in the training objective — rather than relying on preference data alone.

## Complexity / timeline / compute band

**Complexity:** Very High · **Timeline:** 12–20 weeks · **Compute:** multi-GPU, sustained, plus substantial exploration time before training starts

## Tech stack subset

This scenario doesn't introduce much new tooling — it composes Scenario 5 (SAE) and Scenario 6 (fine-tuning), with nnsight for intervention testing along the way. Beyond the shared tools in `core-stack.md` and the scenario-specific tools already covered in 05 and 06:

| Tool | Purpose | Notes |
|---|---|---|
| **SAE Lens / TransformerLens** | Feature discovery | Same as Scenario 5 — see that doc for the training/registry workflow. |
| **nnsight** | Validate a feature causally matters | Same as Scenario 4 — a small-scale intervention check before committing to a full fine-tuning run. |
| **TRL / Unsloth / OpenRLHF** | Fine-tuning | Same stack and single-GPU → multi-GPU graduation path as Scenario 6. |
| **Custom loss / reward term** | Mechanistically-informed objective | Not a library — the term added to the training objective (e.g. a penalty or bonus based on an SAE feature's activation) is bespoke to your finding. |
| **Inspect** | Behavior eval *and* structure-preservation check | Beyond the usual pre/post safety eval, also check whether the mechanistic structure you targeted survived fine-tuning. |

## Architecture diagram

```mermaid
%% Scenario 07 — Mech-Guided Fine-tuning
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart TD
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333

    subgraph P1["Phase 1 — mechanistic discovery"]
        SAE["SAE Lens / TransformerLens<br/>candidate feature"]:::emphasis
    end

    subgraph P2["Phase 2 — validate before committing"]
        NNS["nnsight<br/>does the feature causally matter?"]:::emphasis
    end

    subgraph P3["Phase 3 — mech-guided fine-tuning"]
        OBJ["Training objective<br/>LM loss + feature term"]:::standard
        FT["TRL / Unsloth<br/>or OpenRLHF at scale"]:::emphasis
        MODEL["Fine-tuned model"]:::standard
        OBJ --> FT --> MODEL
    end

    EVAL["Inspect<br/>behavior improved AND structure preserved?"]:::emphasis
    TRACK["W&B + DVC"]:::standard

    SAE --> NNS --> OBJ
    MODEL --> EVAL --> TRACK

    style P1 fill:#f7f7f7,stroke:#333,stroke-width:1.5px,color:#333
    style P2 fill:#f7f7f7,stroke:#333,stroke-width:1.5px,color:#333
    style P3 fill:#f7f7f7,stroke:#333,stroke-width:1.5px,color:#333
```

## Workflow steps

1. **Phase 1 — mechanistic discovery:** run (or reuse) Scenario 5's SAE work to find a feature that correlates with the safety property you care about.
2. **Phase 2 — validate before committing:** use nnsight to test the feature's causal effect at small scale (Scenario 4's technique) before designing a full fine-tuning run around it — a correlated feature that turns out not to be causal wastes a very expensive Phase 3.
3. Design the training objective: typically the standard LM/preference loss plus a term that rewards or penalizes the target feature's activation.
4. **Phase 3 — fine-tune** using Scenario 6's stack and graduation path (TRL/Unsloth to start, OpenRLHF if multi-GPU is needed).
5. Evaluate on two axes: did the target behavior improve (Inspect eval), and did the discovered structure survive fine-tuning — does the feature still mean what it meant before? Fine-tuning can silently destroy the exact mechanism you were trying to leverage.
6. Document findings for scrutiny — mechanistic claims tied to a single fine-tuning run are easy to overclaim.

## Infra requirements & cost band

Multi-GPU, sustained 8–16 weeks (300–600 GPU hours across exploration and training). Rough estimate carried from the original proposal: **$5000–12000**. Treat as a starting estimate to reverify, not a quote.
