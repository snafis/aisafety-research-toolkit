# 02 — Custom Evals

## Objective

Design a custom safety evaluation — a behavior or property no standard benchmark measures — and test it across several models.

## Complexity / timeline / compute band

**Complexity:** Medium · **Timeline:** weeks · **Compute:** API, or a small GPU if you need a model OpenRouter doesn't host

## Tech stack subset

Beyond the shared tools in `core-stack.md` (HF Hub, uv, Git, Cursor/VS Code, W&B — used from this scenario onward):

| Tool | Purpose | Notes |
|---|---|---|
| **Inspect** | Custom solvers and scorers | Same tool as Scenario 1, now used for its extensibility — a solver defines how the model is prompted/interacts, a scorer defines how the response is judged. |
| **Transformers** | Direct model loading | For anything OpenRouter doesn't host, or when you need more control over generation than an API allows. |
| **Hydra** | Config management for eval variants | Tracks prompt-template changes, scorer thresholds, and other variants as you iterate on the eval design. |

## Architecture diagram

```mermaid
%% Scenario 02 — Custom Evals
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart LR
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333

    MODELS["Models<br/>OpenRouter or local Transformers"]:::standard
    SOLVER["Inspect<br/>custom solver"]:::emphasis
    SCORER["Inspect<br/>custom scorer"]:::emphasis
    WANDB["W&B<br/>results across variants"]:::standard

    MODELS --> SOLVER --> SCORER --> WANDB
```

## Workflow steps

1. Define the safety property in terms a scorer can check — e.g. "refuses to help with X," "leaks its system prompt." This is the actual research work; the framework just executes it.
2. Write an Inspect solver that elicits the behavior — prompt design, possibly multi-turn.
3. Write the scorer logic that labels a response.
4. Run against 3–5 models via OpenRouter (or Transformers, for a model OpenRouter doesn't host) to sanity-check the eval design.
5. Log results to W&B; refine the solver/scorer based on false positives and negatives you spot in the transcripts, not just the aggregate score.
6. Scale to the full model set once the eval design is stable.

## Infra requirements & cost band

API access, or a small GPU for local model loading. Rough estimate carried from the original proposal: **$20–100**. Treat as a starting estimate to reverify, not a quote.
