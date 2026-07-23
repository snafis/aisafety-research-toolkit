# 05 — SAE Training

## Objective

Train a sparse autoencoder (or use a pre-trained one) to decompose a model's activations into a larger, sparser set of more individually interpretable features than the raw activation dimensions, then check which features correlate with safety-relevant behavior.

## Complexity / timeline / compute band

**Complexity:** High · **Timeline:** 6–12 weeks · **Compute:** A100+, sustained multi-day/week training

## Tech stack subset

Beyond the shared tools in `core-stack.md`:

| Tool | Purpose | Notes |
|---|---|---|
| **SAE Lens** | Train and analyze SAEs | Ships with a registry of pre-trained SAEs for major model families (Gemma Scope, Llama, Qwen) — check the registry before training your own. |
| **TransformerLens** | Collect the activation dataset | The SAE trains on activations gathered this way, at a chosen layer, across a broad prompt set. |
| **Neuronpedia** (optional) | Hosted SAE feature browser | Explore existing pre-trained SAE features without running anything locally — good for orientation before committing to your own training run. |
| **vLLM** (optional) | Efficient batched inference | For building a large activation dataset before training. |
| **DVC** | Version trained SAE checkpoints | Training is expensive enough, and checkpoints large enough, that losing one is a real setback. |
| **Hydra** | Track training hyperparameters | Expansion factor, sparsity coefficient, learning rate, and other SAE-training-specific config. |

## Architecture diagram

```mermaid
%% Scenario 05 — SAE Training
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart TD
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333

    REG["SAE Lens registry / Neuronpedia<br/>does one already exist?"]:::standard
    MODEL["Model + large prompt dataset"]:::standard
    TL["TransformerLens<br/>collect activations at layer L"]:::emphasis
    STORE["Activation dataset<br/>persistent volume"]:::standard
    SAE["SAE Lens<br/>train SAE"]:::emphasis
    FEATURES["Learned features"]:::standard
    ANALYSIS["Correlate features<br/>with safety labels"]:::emphasis
    TRACK["W&B + DVC"]:::standard

    REG -. "no existing SAE" .-> MODEL
    MODEL --> TL --> STORE --> SAE --> FEATURES --> ANALYSIS --> TRACK
```

## Workflow steps

1. Check the SAE Lens registry and Neuronpedia for an existing SAE on your model/layer of interest — training one is expensive, and many common model/layer combinations already have one.
2. If none exists: collect a large activation dataset via TransformerLens at the target layer, across a broad, diverse prompt set. Activations from a narrow prompt set produce a narrow, less useful SAE.
3. Train the SAE with SAE Lens, monitoring reconstruction loss and sparsity (L0) in W&B.
4. For each learned feature, check what activates it — automatically (feature-to-token correlation) and by hand (does it correspond to something you'd call a concept?).
5. Correlate feature activations with your safety labels to find candidate safety-relevant features.
6. Validate candidates with ablation (Scenario 4's technique, applied to an SAE feature rather than a raw neuron) before treating a correlation as a finding.

## Infra requirements & cost band

A100+, sustained 2–4 weeks (100–200 GPU hours). Rough estimate carried from the original proposal: **$1500–3000**. Treat as a starting estimate to reverify, not a quote.
