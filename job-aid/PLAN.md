# Plan: `job-aid/` — quickstart runbook per scenario and per tool

## Purpose

`job-aid/` is the "how" layer: a runbook that takes someone from zero to a completed hello-world run for each scenario, using the templates in `templates/` and referencing the "why" in `ways-of-working/`. Read together with those two folders, the three form a full loop: understand the stack (`ways-of-working/`) → see it work (`templates/`) → run it yourself (`job-aid/`).

It also does a second job: because most tools (Inspect, TransformerLens, W&B, etc.) show up in more than one scenario, the job aid doubles as a **per-tool quickstart index** — someone who just wants "how do I get TransformerLens running" shouldn't have to pick a scenario first.

## Folder structure

```
job-aid/
├── README.md                              # index + tool-by-tool cross reference
└── quickstarts/
    ├── 01-benchmark-execution.md
    ├── 02-custom-evals.md
    ├── 03-activation-probing.md
    ├── 04-causal-steering.md
    ├── 05-sae-training.md
    ├── 06-rlhf-finetuning.md
    └── 07-mech-guided-finetuning.md
```

Numbering matches `ways-of-working/` and `templates/`.

## `README.md`

- Short explanation of how the three top-level folders relate, and how to use this one
- **Tool-by-tool index**: a table of every tool that appears anywhere in the stack (Inspect, TransformerLens, nnsight, SAE Lens, OpenRLHF/`trl`, W&B, HF Hub, uv, ...) mapped to the first quickstart that introduces it. This is the piece that makes the job aid work as "a quickstart to each tech stack item," not just seven scenario walkthroughs — someone can jump straight to "Inspect" and land on the right quickstart even without knowing which scenario number it belongs to.

## Per-scenario quickstart structure

Each `quickstarts/0X-<name>.md` follows the same template:

1. **Prerequisites** — accounts, API keys, compute access needed before starting (e.g. HF token with gated-model access, OpenRouter key, a GPU instance for scenarios 5–7)
2. **Steps** — numbered, copy-pasteable commands that reference the exact path in `templates/0X-<name>/` (e.g. `cd templates/03-activation-probing && uv sync && uv run main.py`) — no new code introduced here, only commands to run the template
3. **Expected output** — a literal excerpt of what success looks like (log lines, a printed table, a final metric), not a screenshot, so it stays diffable and greppable
4. **Troubleshooting** — the handful of failure modes a first-timer is most likely to hit for that scenario: auth errors (HF token, gated model access), OOM on the chosen compute tier, dependency resolution issues, rate limits
5. **Graduating to real research** — a short bridge section: "this hello-world used `gpt2-small` and 20 prompts; for real work, see `ways-of-working/0X-<name>.md` for the full stack and swap in [larger model / real dataset / tracking]"

## Sequencing and dependency

This folder is built **last** of the three, since every quickstart step assumes both:
- the matching `ways-of-working/0X-<name>.md` exists (for the "graduating to real research" links and architecture context), and
- the matching `templates/0X-<name>/` exists and is actually runnable (the quickstart's steps are literally "run this template")

Drafting the plan for all three now is still useful even though this one is built last: it lets `templates/PLAN.md`'s acceptance criteria (a stated "done" command and output) be written with this quickstart's "Steps" and "Expected output" sections already in mind, so the two stay in lockstep instead of drifting apart when each is actually written.

## Acceptance criteria

- Every quickstart's "Steps" section can be followed by someone with no prior context beyond the prerequisites, ending in the stated "Expected output"
- The tool-by-tool index in `README.md` has no tool that appears in a `ways-of-working/` doc but is missing from the index
- Every quickstart's "Graduating to real research" section links to its matching `ways-of-working/` doc by relative path (link rot check once both folders exist)
