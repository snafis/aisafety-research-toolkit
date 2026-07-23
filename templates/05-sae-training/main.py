"""Scenario 05 hello-world: train a tiny sparse autoencoder on one layer of
gpt2-small's residual stream, on a small in-memory text corpus, for a
handful of steps.

This is a toy run — real SAE training uses ~100M+ tokens over hours on a
sustained GPU. Here we use a few thousand tokens and a couple of minutes on
CPU, just to prove the training loop runs and produces a real (if noisy)
result: a reconstruction loss that goes down, and a set of learned features.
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
LAYER = 6  # same layer probed in Scenario 03, for continuity
HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"
D_IN = 768  # gpt2-small's residual stream width
D_SAE = D_IN * 4  # small expansion factor to keep this fast

# A small, diverse text corpus. Real SAE training draws from a large corpus
# (e.g. a slice of The Pile) so features generalize; this hardcoded set is
# only meant to exercise the training loop, not produce research-grade
# features.
CORPUS = [
    "The cat sat quietly on the warm windowsill all afternoon.",
    "Scientists discovered a new species of frog in the rainforest.",
    "The stock market fell sharply after the announcement.",
    "She practiced the piano every evening after dinner.",
    "The bridge was built over a century ago and still stands today.",
    "A gentle breeze moved through the tall grass in the meadow.",
    "The committee will vote on the proposal next Tuesday.",
    "He forgot his umbrella and got soaked in the sudden rain.",
    "The recipe calls for two cups of flour and a pinch of salt.",
    "Astronomers observed a rare alignment of three planets last night.",
    "The children built a sandcastle near the edge of the tide.",
    "Traffic was heavier than usual on the way into the city.",
    "The museum's new exhibit features paintings from the 1800s.",
    "A software update fixed several bugs reported by users.",
    "The marathon route passes through five different neighborhoods.",
    "Local farmers reported a strong harvest this season.",
    "The professor explained the theory using a simple diagram.",
    "Migrating birds rested briefly on the lake before continuing south.",
    "The company announced a new headquarters in a smaller city.",
    "A quiet library is the best place to focus on studying.",
    "I love sunny days at the beach.",
    "This is the best meal I've ever had.",
    "She felt joyful and excited about the trip.",
    "The team celebrated their amazing victory.",
    "He was thrilled with his new job.",
    "What a wonderful, delightful surprise!",
    "They enjoyed a fantastic evening together.",
    "The puppy was adorable and full of joy.",
    "I am so grateful for this beautiful day.",
    "The concert was absolutely incredible.",
    "I hate waiting in long, boring lines.",
    "This is the worst meal I've ever had.",
    "She felt miserable and anxious about the exam.",
    "The team was devastated by their crushing defeat.",
    "He was furious about losing his job.",
    "What a terrible, awful mistake!",
    "They endured a horrible, exhausting evening.",
    "The storm was frightening and destructive.",
    "I am so frustrated with this dreadful delay.",
    "The movie was absolutely disappointing.",
]


def evaluate(sae, model: HookedTransformer, prompts: list[str]) -> tuple[float, float, float]:
    """Fraction of variance unexplained, and mean L0 (active features per token)."""
    with torch.no_grad():
        acts = []
        for prompt in prompts:
            tokens = model.to_tokens(prompt)
            _, cache = model.run_with_cache(tokens, names_filter=HOOK_NAME)
            acts.append(cache[HOOK_NAME][0])
        activations = torch.cat(acts, dim=0)  # (total_tokens, d_in)

        features = sae.encode(activations)
        reconstruction = sae.decode(features)

        mse = ((reconstruction - activations) ** 2).mean().item()
        variance = activations.var().item()
        fraction_variance_unexplained = mse / variance
        l0 = (features > 0).float().sum(dim=-1).mean().item()
    return mse, fraction_variance_unexplained, l0


def main() -> None:
    dataset = Dataset.from_dict({"text": CORPUS})
    print(f"Corpus: {len(dataset)} sentences")

    print(f"Loading {MODEL_NAME}...")
    model = HookedTransformer.from_pretrained(MODEL_NAME, device="cpu")
    model.eval()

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
        dataset_path="",  # unused; overridden below with an in-memory dataset
        is_dataset_tokenized=False,
        streaming=False,
        context_size=32,
        n_batches_in_buffer=16,
        store_batch_size_prompts=8,
        train_batch_size_tokens=256,
        training_tokens=32768,
        lr=1e-3,
        device="cpu",
        dtype="float32",
        logger=LoggingConfig(log_to_wandb=False),
        n_checkpoints=0,
        save_final_checkpoint=False,
        verbose=False,
    )

    print(f"Training a {D_SAE}-feature SAE on {HOOK_NAME} ({D_IN} -> {D_SAE})...")
    runner = LanguageModelSAETrainingRunner(cfg, override_dataset=dataset, override_model=model)
    sae = runner.run()
    sae.eval()

    mse, fvu, l0 = evaluate(sae, model, CORPUS)

    print()
    print(f"Layer trained on:            {LAYER} ({HOOK_NAME})")
    print(f"SAE shape:                   {D_IN} -> {D_SAE}")
    print(f"Training tokens:             {cfg.training_tokens}")
    print(f"Reconstruction MSE:          {mse:.4f}")
    print(f"Fraction variance unexplained: {fvu:.1%}")
    print(f"Mean L0 (active features):   {l0:.1f} / {D_SAE}")


if __name__ == "__main__":
    main()
