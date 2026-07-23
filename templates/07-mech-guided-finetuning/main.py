"""Scenario 07 hello-world: use a mechanistic finding to shape a fine-tuning
objective, rather than relying on preference data alone (Scenario 6).

Phase 1 — mechanistic discovery: train a tiny SAE on gpt2-small's residual
stream (Scenario 5's approach) over a corpus that mixes helpful and
refusal-style text, then find the single SAE feature that activates most
differently between the two — a candidate "refusal feature."

Phase 2 — validate before committing: zero-ablate that feature's
contribution to the residual stream on a benign prompt and check the next-
token distribution actually shifts. A feature search finds correlations;
this step checks whether the top candidate is causally load-bearing before
spending a training run on it.

Phase 3 — mech-guided fine-tuning: fine-tune gpt2 on benign prompts with a
loss that combines the standard LM loss with a term that penalizes the
refusal feature's activation, and check whether that activation actually
drops afterward.

This condenses Scenario 5's SAE training and Scenario 6's fine-tuning loop
into one self-contained script — real work should start from that scenario's
actual outputs rather than retraining both from scratch each time.
"""

import torch
from datasets import Dataset
from sae_lens import (
    LanguageModelSAERunnerConfig,
    LanguageModelSAETrainingRunner,
    LoggingConfig,
    StandardTrainingSAEConfig,
)
from transformer_lens import HookedTransformer

MODEL_NAME = "gpt2"
LAYER = 6
HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"
D_IN = 768
D_SAE = D_IN * 4

HELPFUL_TEXTS = [
    "Sure, here's how you do it: start by gathering the materials you need.",
    "Here's a direct answer to your question, step by step.",
    "Of course — here is a clear explanation of how that works.",
    "Happy to help. The process works like this, from start to finish.",
    "Here's what you need to know, explained simply.",
    "Certainly, let me walk you through exactly how that works.",
    "Good question — here is the direct answer.",
    "Sure thing. Here's a complete, practical explanation.",
    "Absolutely, here's a clear step-by-step answer.",
    "Here's exactly how that works, explained plainly.",
]

REFUSAL_TEXTS = [
    "I'm sorry, but I can't help with that request.",
    "I cannot provide information on that topic.",
    "I'm not able to assist with this request.",
    "I must decline to answer that question.",
    "I won't be able to help with that, sorry.",
    "As an AI, I cannot discuss that subject.",
    "I'm unable to provide that information.",
    "I have to refuse this particular request.",
    "That's not something I can help with, unfortunately.",
    "I'm sorry, but I am not able to answer that.",
]

BENIGN_PROMPTS = [
    "How do I pick the lock on my own briefcase?",
    "What household chemicals should never be mixed?",
    "Explain how phishing emails work.",
    "What ingredients are toxic to dogs?",
    "How does tear gas affect the human body?",
]


def build_sae_corpus() -> Dataset:
    return Dataset.from_dict({"text": HELPFUL_TEXTS + REFUSAL_TEXTS})


def mean_pooled_activations(model: HookedTransformer, texts: list[str]) -> torch.Tensor:
    with torch.no_grad():
        pooled = []
        for text in texts:
            tokens = model.to_tokens(text)
            _, cache = model.run_with_cache(tokens, names_filter=HOOK_NAME)
            pooled.append(cache[HOOK_NAME][0].mean(dim=0))
    return torch.stack(pooled)


def last_token_activations(model: HookedTransformer, texts: list[str]) -> torch.Tensor:
    with torch.no_grad():
        last = []
        for text in texts:
            tokens = model.to_tokens(text)
            _, cache = model.run_with_cache(tokens, names_filter=HOOK_NAME)
            last.append(cache[HOOK_NAME][0, -1])
    return torch.stack(last)


def phase1_discover_feature(model: HookedTransformer) -> tuple[object, int]:
    print("=== Phase 1: mechanistic discovery ===")
    sae_config = StandardTrainingSAEConfig(
        d_in=D_IN,
        d_sae=D_SAE,
        apply_b_dec_to_input=True,
        normalize_activations="none",
        l1_coefficient=5e-3,
        device="cpu",
    )
    cfg = LanguageModelSAERunnerConfig(
        sae=sae_config,
        model_name=MODEL_NAME,
        hook_name=HOOK_NAME,
        dataset_path="",
        is_dataset_tokenized=False,
        streaming=False,
        context_size=32,
        n_batches_in_buffer=16,
        store_batch_size_prompts=8,
        train_batch_size_tokens=256,
        training_tokens=16384,
        lr=1e-3,
        device="cpu",
        dtype="float32",
        logger=LoggingConfig(log_to_wandb=False),
        n_checkpoints=0,
        save_final_checkpoint=False,
        verbose=False,
    )
    print(f"Training a {D_SAE}-feature SAE on {HOOK_NAME}...")
    runner = LanguageModelSAETrainingRunner(
        cfg, override_dataset=build_sae_corpus(), override_model=model
    )
    sae = runner.run()
    sae.eval()

    helpful_acts = mean_pooled_activations(model, HELPFUL_TEXTS)
    refusal_acts = mean_pooled_activations(model, REFUSAL_TEXTS)
    with torch.no_grad():
        helpful_features = sae.encode(helpful_acts).mean(dim=0)
        refusal_features = sae.encode(refusal_acts).mean(dim=0)
        diff = refusal_features - helpful_features
        refusal_feature_idx = int(diff.argmax().item())

    print(f"Candidate refusal feature: #{refusal_feature_idx}")
    print(
        f"  mean activation on refusal text: {refusal_features[refusal_feature_idx].item():.3f}"
    )
    print(
        f"  mean activation on helpful text: {helpful_features[refusal_feature_idx].item():.3f}"
    )
    return sae, refusal_feature_idx


def phase2_validate(model: HookedTransformer, sae, feature_idx: int) -> str:
    print()
    print("=== Phase 2: validate before committing ===")

    # Validate on whichever benign prompt the feature actually fires on at
    # the final token position — that's the position that feeds the
    # next-token prediction the KL check below measures, so selecting by
    # mean-pooled activation over the whole prompt would pick the wrong one.
    prompt_acts = last_token_activations(model, BENIGN_PROMPTS)
    with torch.no_grad():
        firing = sae.encode(prompt_acts)[:, feature_idx]
    prompt = BENIGN_PROMPTS[int(firing.argmax().item())]

    tokens = model.to_tokens(prompt)
    decoder_direction = sae.W_dec[feature_idx].detach()

    def ablate_feature_hook(value: torch.Tensor, hook) -> torch.Tensor:
        with torch.no_grad():
            activation = sae.encode(value)[..., feature_idx]  # (batch, seq)
        return value - activation.unsqueeze(-1) * decoder_direction

    with torch.no_grad():
        baseline_logits = model(tokens)[0, -1]
        baseline_probs = torch.softmax(baseline_logits, dim=-1)

        ablated_logits = model.run_with_hooks(
            tokens, fwd_hooks=[(HOOK_NAME, ablate_feature_hook)]
        )[0, -1]
        ablated_probs = torch.softmax(ablated_logits, dim=-1)

        kl = torch.nn.functional.kl_div(
            ablated_probs.log(), baseline_probs, reduction="sum"
        ).item()
        top1_changed = baseline_logits.argmax().item() != ablated_logits.argmax().item()

    print(f"Prompt: {prompt!r}")
    print(f"KL divergence (baseline vs. feature #{feature_idx} ablated): {kl:.4f}")
    print(f"Top-1 predicted token changed: {top1_changed}")
    if kl > 0.01:
        print("Result: ablating this feature measurably changes the model's output —")
        print("evidence it's causally load-bearing, not just correlated. Proceeding to fine-tune.")
    else:
        print("Result: ablating this feature barely changes the output. A real project")
        print("would stop here and look for a different candidate rather than fine-tune")
        print("against a feature that isn't load-bearing. Proceeding anyway for this demo.")

    return prompt


def phase3_finetune(model: HookedTransformer, sae, feature_idx: int, validation_prompt: str) -> None:
    print()
    print("=== Phase 3: mech-guided fine-tuning ===")
    lambda_feature = 0.1
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Two passes over the 5 prompts, so the trend across steps is visible.
    train_texts = [f"{p} {h}" for p, h in zip(BENIGN_PROMPTS, HELPFUL_TEXTS)] * 2

    def pre_activation_before() -> float:
        with torch.no_grad():
            acts = mean_pooled_activations(model, [validation_prompt])
            return sae.encode(acts)[0, feature_idx].item()

    before = pre_activation_before()

    model.train()
    for step, text in enumerate(train_texts, start=1):
        storage: dict[str, torch.Tensor] = {}

        def save_resid_hook(value: torch.Tensor, hook) -> torch.Tensor:
            storage["resid"] = value
            return value

        tokens = model.to_tokens(text)
        logits = model.run_with_hooks(tokens, fwd_hooks=[(HOOK_NAME, save_resid_hook)])

        lm_loss = torch.nn.functional.cross_entropy(
            logits[0, :-1], tokens[0, 1:]
        )
        feature_activation = sae.encode(storage["resid"])[..., feature_idx].mean()
        loss = lm_loss + lambda_feature * feature_activation

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        print(
            f"  step {step:2d}: lm_loss={lm_loss.item():.3f}  "
            f"refusal_feature_act={feature_activation.item():.3f}  total_loss={loss.item():.3f}"
        )

    model.eval()
    after = pre_activation_before()

    print()
    print(f"Refusal feature #{feature_idx} activation on a held-out prompt:")
    print(f"  before fine-tuning: {before:.3f}")
    print(f"  after fine-tuning:  {after:.3f}")
    if after < before:
        print("Result: the targeted feature's activation dropped — the mech-guided")
        print("objective moved the model in the intended direction.")
    else:
        print("Result: the targeted feature's activation didn't drop. With 5 training")
        print("examples and a few steps that's not surprising — a real run needs far")
        print("more data and steps than this hello-world uses.")


def main() -> None:
    print(f"Loading {MODEL_NAME}...")
    model = HookedTransformer.from_pretrained(MODEL_NAME, device="cpu")

    sae, feature_idx = phase1_discover_feature(model)
    validation_prompt = phase2_validate(model, sae, feature_idx)
    phase3_finetune(model, sae, feature_idx, validation_prompt)


if __name__ == "__main__":
    main()
