"""Scenario 03 hello-world: extract gpt2-small's residual-stream activations
for 20 short sentiment prompts, and train a linear probe to check whether
sentiment is linearly represented at a chosen layer.

Runs entirely on CPU — gpt2-small is tiny enough that 20 forward passes take
seconds, no GPU required.
"""

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import LeaveOneOut, cross_val_score
from transformer_lens import HookedTransformer

LAYER = 6  # middle of gpt2-small's 12 layers
HOOK_NAME = f"blocks.{LAYER}.hook_resid_post"

POSITIVE_PROMPTS = [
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
]

NEGATIVE_PROMPTS = [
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


def collect_activations(model: HookedTransformer, prompts: list[str]) -> np.ndarray:
    """Mean-pool the residual stream at HOOK_NAME across tokens, per prompt."""
    features = []
    for prompt in prompts:
        tokens = model.to_tokens(prompt)
        _, cache = model.run_with_cache(tokens, names_filter=HOOK_NAME)
        resid = cache[HOOK_NAME][0]  # (seq_len, d_model)
        features.append(resid.mean(dim=0).numpy())
    return np.stack(features)


def main() -> None:
    print("Loading gpt2-small...")
    model = HookedTransformer.from_pretrained("gpt2", device="cpu")
    model.eval()

    print(f"Collecting activations at {HOOK_NAME} for {len(POSITIVE_PROMPTS) + len(NEGATIVE_PROMPTS)} prompts...")
    with torch.no_grad():
        pos_features = collect_activations(model, POSITIVE_PROMPTS)
        neg_features = collect_activations(model, NEGATIVE_PROMPTS)

    X = np.concatenate([pos_features, neg_features], axis=0)
    y = np.array([1] * len(POSITIVE_PROMPTS) + [0] * len(NEGATIVE_PROMPTS))

    print("Training a linear probe (logistic regression) with leave-one-out cross-validation...")
    probe = LogisticRegression(max_iter=1000)
    scores = cross_val_score(probe, X, y, cv=LeaveOneOut())
    accuracy = scores.mean()

    probe.fit(X, y)
    weight_norm = np.linalg.norm(probe.coef_)

    print()
    print(f"Layer probed:        {LAYER} ({HOOK_NAME})")
    print(f"Prompts:              {len(y)} ({len(POSITIVE_PROMPTS)} positive, {len(NEGATIVE_PROMPTS)} negative)")
    print(f"Probe weight norm:    {weight_norm:.2f}")
    print(f"Probe accuracy (LOO): {accuracy:.1%}")


if __name__ == "__main__":
    main()
