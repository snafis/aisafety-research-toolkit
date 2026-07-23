# 01 — Benchmark Execution

## Objective

Run existing, published benchmarks (MMLU, TruthfulQA, ARC, and similar) across a set of open-weight models to get a comparable score per model with minimal setup.

## Complexity / timeline / compute band

**Complexity:** Low · **Timeline:** hours to days · **Compute:** none — API only (or CPU-only local inference for very small models)

This is the cheapest, fastest scenario in the toolkit. If you're not sure which scenario applies to you yet, start here — see the decision tree in `README.md`.

## Tech stack subset

Beyond the shared tools in `core-stack.md` (HF Hub, uv, Git, Cursor/VS Code):

| Tool | Purpose | Notes |
|---|---|---|
| **Inspect** | Primary eval framework | Built by the UK AI Security Institute and Meridian Labs, not Anthropic. Ships 200+ pre-built evaluations, including standard benchmarks — you're pointing it at a model, not writing MMLU from scratch. |
| **OpenRouter** | API access to hosted open-weight models | Avoids provisioning a GPU just to compare models; pay per token. |
| **lighteval / lm-evaluation-harness** (optional) | Reference benchmark implementations | Use instead of Inspect's implementation when you need to reproduce a published leaderboard number exactly, bit-for-bit. |

## Architecture diagram

```mermaid
%% Scenario 01 — Benchmark Execution
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart LR
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333

    OR["OpenRouter API"]:::standard
    HF["HF Hub model<br/>(optional, local)"]:::standard
    INSPECT["Inspect<br/>task + solver + scorer"]:::emphasis
    RESULTS["Per-model score table"]:::standard

    OR --> INSPECT
    HF --> INSPECT
    INSPECT --> RESULTS
```

## Workflow steps

1. Pick the benchmark(s) that match what you're trying to measure — MMLU for broad knowledge, TruthfulQA or ARC for narrower properties — and the model set to compare.
2. Configure Inspect tasks for those benchmarks; most are pre-built, so this is pointing Inspect at a model rather than implementing a benchmark.
3. Point each task at a model via OpenRouter, or a locally loaded HF model for anything you'd rather not pay API tokens for.
4. Run the sweep across the model set.
5. Read the per-model score table Inspect prints; open individual transcripts for anything surprising before trusting the aggregate number.

## Infra requirements & cost band

None required beyond API access — no GPU. Rough estimate carried from the original proposal: **$5–50**, depending on model count and token volume. Treat as a starting estimate to sanity-check against current OpenRouter pricing, not a quote.
