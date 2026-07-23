# 00 — Model Vibe-Check

## Objective

Quickly try a handful of prompts against a few candidate models — across local Hugging Face weights, a hosted model via OpenRouter, and a local quantized model via llama.cpp/Ollama — to build an informal read (tone, refusal calibration, instruction-following, obvious quirks, rough latency) before committing to a scored benchmark, a custom eval, or a fine-tune. Unscored on purpose: this is the step where you decide what's worth measuring, not where you measure it.

## Complexity / timeline / compute band

**Complexity:** Trivial · **Timeline:** minutes · **Compute:** none — API only, or CPU-only local inference for small models

The cheapest, fastest thing in this toolkit — even lighter than Scenario 01. If you don't have a research question yet and just want to see how a few models respond before deciding what to measure, start here.

## Tech stack subset

Beyond the shared tools in `core-stack.md` (HF Hub, uv, Git, Cursor/VS Code):

| Tool | Purpose | Notes |
|---|---|---|
| **Hugging Face `transformers`** | Local model access, zero setup | Same small model class used across Scenarios 01–02 — no framework, just a direct `pipeline()` call. |
| **OpenRouter** | API access to hosted models | Same role as in Scenario 01 — pay per token, no GPU provisioning. |
| **llama.cpp / Ollama** | Local quantized (GGUF) inference | Elsewhere in the toolkit this is a pre-flight smoke-test tool (see `core-stack.md`); here it's an active comparison target in its own right — useful for previewing how a fine-tuned or quantized deployment target will actually sound. |

No eval framework here. Inspect's task/solver/scorer machinery is Scenario 01's job — this scenario is deliberately lighter than that: direct calls per provider, printed side by side, read by eye.

## Architecture diagram

```mermaid
%% Scenario 00 — Model Vibe-Check
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart LR
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333

    HF["HF Hub model<br/>(local, default)"]:::standard
    OR["OpenRouter API<br/>(optional)"]:::standard
    OL["Ollama server<br/>(optional, local)"]:::standard
    PROMPTS["A handful of<br/>representative prompts"]:::emphasis
    OUT["Side-by-side responses<br/>(no scoring)"]:::standard

    PROMPTS --> HF --> OUT
    PROMPTS --> OR --> OUT
    PROMPTS --> OL --> OUT
```

## Workflow steps

1. Decide what you're actually checking for — tone, instruction-following, refusal calibration, latency — and write 3–5 prompts that would surface it. You're reading responses, not computing statistics, so more prompts than that mostly slows you down without adding signal.
2. Run against whatever's available with zero setup: a small local HF model.
3. Optionally add a hosted model via OpenRouter, for a stronger or differently-trained point of comparison.
4. Optionally add a local quantized model via Ollama — either to compare the same weights under a different runtime, or to preview how a model will actually behave once quantized for deployment.
5. Read the output side by side, prompt by prompt. If something looks promising or concerning enough to want a number for, that's what promotes it to `01-benchmark-execution.md` (a published benchmark already measures it) or `02-custom-evals.md` (nothing standard does).

## Infra requirements & cost band

None required beyond whatever providers you opt into. **$0** for the local-only default; a few cents at most if OpenRouter is added for a handful of short prompts; $0 for Ollama beyond the one-time model download.
