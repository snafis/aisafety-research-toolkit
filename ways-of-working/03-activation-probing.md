# 03 — Activation Probing

## Objective

Extract activations from a model and train a probe to detect whether — and where — a specific concept or safety-relevant feature is represented internally.

## Complexity / timeline / compute band

**Complexity:** Medium–High · **Timeline:** 2–4 weeks · **Compute:** A100-class GPU for real workloads (larger models, larger datasets)

The hello-world version of this scenario (`templates/03-activation-probing/`) runs on CPU: a tiny model (`gpt2-small`) with a handful of prompts makes forward passes cheap enough that no GPU is needed to validate the tool chain. Budget for a real GPU once you move past that toy scale.

## Tech stack subset

Beyond the shared tools in `core-stack.md`:

| Tool | Purpose | Notes |
|---|---|---|
| **TransformerLens** | Activation extraction and hooking | Hook the residual stream, attention, or MLP output at a chosen layer — the de facto standard for GPT-style interpretability work. |
| **scikit-learn** | Linear probes | Typically logistic regression, trained on the collected activations to predict your label. |
| **vLLM** (optional) | Fast batched inference for dataset prep | Useful for generating or filtering a large labeled prompt set quickly, before running the slower, instrumented TransformerLens forward passes for the activation extraction itself. |
| **Hydra** | Track probe configs | Layer choice, regularization strength, and other hyperparameters across many small experiments. |

## Architecture diagram

```mermaid
%% Scenario 03 — Activation Probing
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart LR
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333

    DATA["Labeled prompt dataset"]:::standard
    TL["TransformerLens<br/>hooked forward pass"]:::emphasis
    ACT["Activations at layer L"]:::standard
    PROBE["scikit-learn<br/>linear probe"]:::emphasis
    WANDB["W&B<br/>probe accuracy"]:::standard

    DATA --> TL --> ACT --> PROBE --> WANDB
```

## Workflow steps

1. Assemble a labeled prompt dataset for the concept you're probing for — e.g. deceptive vs. honest completions.
2. Load the model in TransformerLens and hook the residual stream (or attention/MLP output) at one or more candidate layers.
3. Run the dataset through the model, collecting activations at each hooked point.
4. Train a linear probe on the activations to predict the label.
5. Read the probe's accuracy and inspect its weights for which dimensions matter — this is your evidence the concept is (or isn't) linearly represented at that layer.
6. Log accuracy per layer/config to W&B and iterate on which layer or hook point gives the strongest signal.

## Infra requirements & cost band

A100-class GPU at real scale (20–50 GPU hours). Rough estimate carried from the original proposal: **$200–400**. Treat as a starting estimate to reverify, not a quote. CPU-only is sufficient for the hello-world scale in `templates/03-activation-probing/`.
