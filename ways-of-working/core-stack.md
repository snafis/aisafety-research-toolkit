# core-stack.md — shared tooling

Six tools show up in every scenario in this folder, including Scenario 00. They're documented once here; each `0X-<name>.md` doc links back to this file instead of redescribing them, and only lists what's new or specific to that scenario.

**Version policy:** no package is pinned to a version number here. Install with `uv add <package>` and let `uv.lock` track the resolved version — a number written into this file goes stale within weeks.

## Hugging Face Hub

**What it's for:** the primary source for open-weight models and datasets used across all eight scenarios. The `hf` CLI handles authenticated downloads, including gated models (e.g. Llama, Gemma) that need a license acceptance on your HF account first. `hf_transfer` speeds up large downloads (full checkpoints, activation datasets) over a fast connection.

**Install / auth:**
```bash
uv add "huggingface_hub[hf_transfer]"
hf auth login   # paste a token with read access to any gated models you need
export HF_HUB_ENABLE_HF_TRANSFER=1
```

**Referenced by:** all 8 scenarios.

## Git / GitHub

**What it's for:** version control and the central repo for code shared between local and cloud machines. Every scenario's workflow assumes the same repo is checked out on both your laptop and whatever cloud GPU you rent.

**Install / auth:** Git ships with macOS and most cloud GPU images. `gh auth login` if you want the GitHub CLI for PRs/issues from either machine.

**Referenced by:** all 8 scenarios.

## uv

**What it's for:** Python environment and dependency management for every piece of code in this toolkit — no bare `pip install` or `python -m venv` anywhere. Each template/scenario gets its own `pyproject.toml`; setup is always `uv sync` then `uv run <script>`.

**Install / auth:**
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Referenced by:** all 8 scenarios.

## Cursor (local) / VS Code Remote-SSH (cloud GPU)

**What it's for:** the two development surfaces used throughout. Cursor for local coding, prototyping, and smoke-testing on your laptop; VS Code's Remote-SSH extension for sustained work once you're SSH'd into a rented GPU box — same codebase, same GitHub repo, different compute underneath.

**Install / auth:** install Cursor normally; in VS Code add the "Remote - SSH" extension, then add your cloud instance to `~/.ssh/config` so "Connect to Host" finds it.

**Referenced by:** all 8 scenarios — lightly for Scenarios 0–2 (mostly local or API-bound), more heavily from Scenario 3 onward once a cloud GPU is in the loop.

## llama.cpp / Ollama

**What it's for:** local inference on quantized (GGUF) models, running on the dev machine's CPU or Apple Silicon Metal backend — no cloud dependency. Three uses: an active comparison target in Scenario 00's model vibe-check, a pre-flight smoke-test of a prompt/eval/pipeline shape before spending money on a cloud GPU, and running a fine-tuned LoRA adapter's merged weights locally once training is done. Neither tool exposes raw activations — for anything that needs to read or hook internals (Scenarios 3–5, 7), use Transformers/TransformerLens/nnsight instead.

**Install / auth:**
```bash
brew install ollama   # or build llama.cpp from source for more control over quantization
ollama pull <model>
```

**Referenced by:** all 8 scenarios — actively in Scenario 00's vibe-check, for pre-flight smoke-testing from Scenario 01 onward, and specifically in Scenarios 6–7 for validating a fine-tuned model locally after the cloud training run.

## Weights & Biases

**What it's for:** experiment tracking — hyperparameters, metrics, and checkpoints logged across a run, and compared across runs. Used from Scenario 2 onward; Scenario 1 (a one-off benchmark sweep across a handful of models) is cheap and short enough not to need a tracking dashboard, though nothing stops you from adding it.

**Install / auth:**
```bash
uv add wandb
wandb login   # paste an API key from wandb.ai/authorize
```

**Referenced by:** Scenarios 2–7.

---

## The local-dev + cloud-training + local-inference loop

For Scenarios 6–7, and any other GPU-bound step, the cheapest pattern doesn't run everything in the cloud — it brackets a short, metered cloud step with local work on either side:

```
Mac (local)
├─ Code & debug in Cursor / VS Code
├─ Smoke-test via llama.cpp/Ollama on a quantized model
└─ Validate the pipeline on a handful of examples before spending on GPU time

Cloud GPU (Lambda Labs, vast.ai, or RunPod — see research/tech-stack.md §1.7)
├─ SSH in via VS Code Remote-SSH, run the training/fine-tuning script
├─ Download the resulting adapter weights (tens to low hundreds of MB, not the full checkpoint)
└─ Tear the instance down — cost is per-run, not per-month

Mac (local, again)
├─ Load the LoRA weights onto the base model
├─ Run the quantized result locally via llama.cpp/Ollama
└─ No further cost until the next training iteration
```

The expensive step — training — is isolated to a short, metered cloud session. Iteration, debugging, and inference on the result all happen locally at no marginal cost. `06-rlhf-finetuning.md` and `07-mech-guided-finetuning.md` link back to this section rather than re-explain it; default to vast.ai for the training leg when cost matters more than guaranteed availability, Lambda Labs when reliability matters more (see `research/tech-stack.md` §1.1a and §1.7 for the full comparison).

**Automating this loop:** the cloud-GPU step above is manual by default — SSH in, run, download, tear down — which is fine for an occasional run but adds friction once you're iterating on cloud training often enough (typical for Scenarios 5–7). [SkyPilot](https://github.com/skypilot-org/skypilot) (see `research/tooling-directory.md`) automates the same steps from one YAML task: provision → sync your code → run → stream logs back → tear down, across vast.ai, RunPod, or Lambda Cloud without a separate script per provider.

```bash
uv add "skypilot[vast]"
sky launch task.yaml   # provisions, runs, streams logs
sky down my-cluster    # tears the instance down when done
```

```yaml
# task.yaml — minimal example targeting vast.ai
resources:
  infra: vast
  accelerators: V100:1
workdir: .
setup: uv sync
run: uv run python train.py
```

This is optional — the manual loop above needs no extra dependency and is the right default for a one-off run. Reach for SkyPilot once running this loop often enough that automating it pays for itself. Note it doesn't overlap with Hydra or W&B: Hydra (see the tech-stack tables in Scenarios 02, 03, 05, 06) composes *what* an experiment's parameters are, SkyPilot decides *where* it runs, W&B (above) records *what happened* once it's running — adding SkyPilot doesn't reduce the case for either.
