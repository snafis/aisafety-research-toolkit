# 06 — RLHF Fine-tuning

## Objective

Fine-tune a model using preference data — and, where the signal calls for it, full RL — to improve a safety-relevant behavior. This scenario doesn't require grounding the objective in mechanistic findings first; that combination is Scenario 7.

## Complexity / timeline / compute band

**Complexity:** Very High · **Timeline:** 8–16 weeks · **Compute:** single GPU to start, multi-GPU once scaling

For the local-dev + cloud-training + local-inference loop this scenario runs on, see `core-stack.md` rather than repeating it here.

## Tech stack subset

Beyond the shared tools in `core-stack.md`:

| Tool | Purpose | Notes |
|---|---|---|
| **TRL** (Hugging Face) | Primary framework at single-GPU/hello-world scale | Canonical `DPOTrainer` (needs only preference pairs, no separate reward model) plus `PPOTrainer`/`GRPOTrainer` if the signal is better expressed as a reward function. Tightly integrated with Transformers/PEFT — start here. |
| **Unsloth** | Single-GPU speed/memory optimization | Swap in when training speed or VRAM on the single GPU is the bottleneck. Same LoRA/QLoRA fine-tuning TRL supports, with hand-optimized kernels. |
| **OpenRLHF** | Distributed RLHF, multi-GPU | Graduate to this once a single GPU genuinely isn't enough — Ray + vLLM based, built for PPO/REINFORCE++/GRPO/RLOO across multiple GPUs or nodes. Don't reach for it before you need it: its setup overhead (Ray cluster, vLLM serving, DeepSpeed) is disproportionate to a single-GPU run. |
| **PEFT** | LoRA/QLoRA adapters | Used internally by TRL, also usable standalone. |
| **Accelerate** | Multi-GPU / mixed-precision training | Needed once you're past a single GPU. |
| **bitsandbytes** | Quantized training | 8-bit/4-bit training on consumer or mid-tier GPUs. |
| **Inspect** | Pre/post safety eval | Same eval framework as Scenarios 1–2, run on the fine-tuned model and compared against the baseline. |
| **DVC** | Version checkpoints and LoRA adapters | Training is expensive enough, and checkpoints large enough, that losing one is a real setback — same rationale as Scenario 05. |
| **Hydra** | Config management across hyperparameter variants | LoRA rank, learning rate, DPO beta, and other fine-tuning-specific hyperparameters across variants — same pattern as Scenarios 02/03/05. |

## Architecture diagram

```mermaid
%% Scenario 06 — RLHF Fine-tuning
%%{ init: { "theme": "neutral", "flowchart": { "curve": "basis", "padding": 16 } } }%%
flowchart LR
    classDef emphasis fill:#e9e9e9,stroke:#555,stroke-width:1.5px,color:#222
    classDef standard fill:#fff,stroke:#888,stroke-width:1px,color:#333
    classDef subtle   fill:#f0f0f0,stroke:#555,stroke-width:1.5px,color:#222

    PREF["Preference / comparison data"]:::standard
    TRL["TRL<br/>DPOTrainer, PPOTrainer, or GRPOTrainer"]:::emphasis
    ADAPTER["LoRA adapter"]:::standard
    EVAL["Inspect<br/>safety eval, pre vs post"]:::emphasis
    TRACK["W&B + DVC"]:::standard
    SCALE["OpenRLHF<br/>multi-GPU, once one GPU isn't enough"]:::subtle

    PREF --> TRL --> ADAPTER --> EVAL --> TRACK
    TRL -. "scale up" .-> SCALE
```

## Workflow steps

1. Collect preference data: `(prompt, preferred_response, rejected_response)` triplets for the safety property you're targeting.
2. Start with TRL's `DPOTrainer` on a single GPU — it needs only the preference pairs, no separately-trained reward model, and is the fastest path to a working fine-tune. Reach for PPO/GRPO (also in TRL) if your signal is better expressed as a reward function than pairwise preferences.
3. If training speed or memory on the single GPU is the bottleneck, move the same LoRA setup onto Unsloth.
4. Evaluate the fine-tuned model with the same Inspect eval used pre-training, and compare.
5. Version the adapter and log training curves plus eval deltas.
6. Only move to OpenRLHF's distributed setup once the approach is validated at single-GPU scale and more throughput or a full multi-GPU RL loop is actually needed.

## Infra requirements & cost band

Single GPU to start (see `core-stack.md`'s local-dev + cloud-training + local-inference loop); multi-GPU once scaling to OpenRLHF. Original cost estimate at full multi-GPU RLHF scale, carried from the proposal: **$3000–8000** (200–400 GPU hours) — reverify. A single-GPU LoRA/DPO run is far cheaper than this band; see `templates/06-rlhf-finetuning/` for an actual hello-world figure once that template is built.
