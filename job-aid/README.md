# job-aid/

The "how" layer. Each quickstart in `quickstarts/` takes you from zero to a completed hello-world run for one scenario, using the runnable code in `templates/` and pointing back to the full stack described in `ways-of-working/`. Read together, the three folders form a loop: understand the stack (`ways-of-working/`) → see it work (`templates/`) → run it yourself (`job-aid/`).

If you don't yet know which scenario applies to you, start with the decision tree in [`ways-of-working/README.md`](../ways-of-working/README.md#which-scenario-applies-to-me) — it routes by research question, not by tool familiarity.

## Quickstarts

| # | Scenario | Quickstart |
|---|---|---|
| 00 | Model Vibe-Check | [00-model-vibe-check.md](quickstarts/00-model-vibe-check.md) |
| 01 | Benchmark Execution | [01-benchmark-execution.md](quickstarts/01-benchmark-execution.md) |
| 02 | Custom Evals | [02-custom-evals.md](quickstarts/02-custom-evals.md) |
| 03 | Activation Probing | [03-activation-probing.md](quickstarts/03-activation-probing.md) |
| 04 | Causal Steering | [04-causal-steering.md](quickstarts/04-causal-steering.md) |
| 05 | SAE Training | [05-sae-training.md](quickstarts/05-sae-training.md) |
| 06 | RLHF Fine-tuning | [06-rlhf-finetuning.md](quickstarts/06-rlhf-finetuning.md) |
| 07 | Mech-Guided Fine-tuning | [07-mech-guided-finetuning.md](quickstarts/07-mech-guided-finetuning.md) |

## Tool-by-tool index

Most tools in this toolkit show up in more than one scenario. If you just want "how do I get TransformerLens running" without picking a scenario first, find it here and jump straight to the quickstart that introduces it — the steps there stand on their own even if the rest of that scenario isn't what you're after.

| Tool | Purpose | First introduced in |
|---|---|---|
| Hugging Face Hub | Source for open-weight models and datasets | [00](quickstarts/00-model-vibe-check.md) |
| Git / GitHub | Version control, shared repo between local and cloud | [00](quickstarts/00-model-vibe-check.md) |
| uv | Python environment and dependency management | [00](quickstarts/00-model-vibe-check.md) |
| Cursor / VS Code Remote-SSH | Local coding and remote GPU development | [00](quickstarts/00-model-vibe-check.md) |
| llama.cpp / Ollama | Local inference on quantized models — vibe-check comparison target, and pre-flight smoke-testing from Scenario 01 onward | [00](quickstarts/00-model-vibe-check.md) |
| OpenRouter | API access to hosted open-weight models | [00](quickstarts/00-model-vibe-check.md) |
| Inspect | Eval framework — benchmarks, custom solvers/scorers | [01](quickstarts/01-benchmark-execution.md) |
| lighteval / lm-evaluation-harness | Reference benchmark implementations (optional) | [01](quickstarts/01-benchmark-execution.md) |
| Weights & Biases | Experiment tracking | [02](quickstarts/02-custom-evals.md) |
| Transformers | Direct model loading | [00](quickstarts/00-model-vibe-check.md) |
| Hydra | Config management across eval/training variants | [02](quickstarts/02-custom-evals.md) |
| TransformerLens | Activation extraction and hooking | [03](quickstarts/03-activation-probing.md) |
| scikit-learn | Linear probes | [03](quickstarts/03-activation-probing.md) |
| vLLM | Fast batched inference for dataset prep (optional) | [03](quickstarts/03-activation-probing.md) |
| nnsight | Causal intervention and patching | [04](quickstarts/04-causal-steering.md) |
| nnterp | Consistent intervention interface across model families (optional) | [04](quickstarts/04-causal-steering.md) |
| DVC | Version intervention configs and checkpoints | [04](quickstarts/04-causal-steering.md) |
| SAE Lens | Train and analyze sparse autoencoders | [05](quickstarts/05-sae-training.md) |
| Neuronpedia | Hosted SAE feature browser (optional) | [05](quickstarts/05-sae-training.md) |
| TRL | DPO/PPO/GRPO fine-tuning at single-GPU scale | [06](quickstarts/06-rlhf-finetuning.md) |
| Unsloth | Single-GPU speed/memory optimization for fine-tuning | [06](quickstarts/06-rlhf-finetuning.md) |
| OpenRLHF | Distributed RLHF across multiple GPUs | [06](quickstarts/06-rlhf-finetuning.md) |
| PEFT | LoRA/QLoRA adapters | [06](quickstarts/06-rlhf-finetuning.md) |
| Accelerate | Multi-GPU / mixed-precision training | [06](quickstarts/06-rlhf-finetuning.md) |
| bitsandbytes | Quantized (8-bit/4-bit) training | [06](quickstarts/06-rlhf-finetuning.md) |

Scenario 07 composes 05 and 06 (plus nnsight, already covered under 04) rather than introducing new tooling of its own.
