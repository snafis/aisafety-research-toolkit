"""Scenario 04 hello-world: one hypothesis, one ablation.

Hypothesis: gpt2-small's factual recall of "the Eiffel Tower is in the city
of ___" depends causally on a specific layer's MLP computation, not just on
earlier attention moving the right information into the residual stream.

Test: zero-ablate that layer's MLP output on the forward pass and measure
the drop in the logit for the correct next token (" Paris") relative to a
clean baseline. Runs on CPU — a single forward pass on gpt2-small is cheap.
"""

import torch
from transformer_lens import HookedTransformer

PROMPT = "The Eiffel Tower is located in the city of"
TARGET_TOKEN = " Paris"
ABLATE_LAYER = 10  # hypothesis: a late-ish MLP layer carries this fact
HOOK_NAME = f"blocks.{ABLATE_LAYER}.hook_mlp_out"


def zero_ablation_hook(value: torch.Tensor, hook) -> torch.Tensor:
    return torch.zeros_like(value)


def main() -> None:
    print("Loading gpt2-small...")
    model = HookedTransformer.from_pretrained("gpt2", device="cpu")
    model.eval()

    target_id = model.to_single_token(TARGET_TOKEN)
    tokens = model.to_tokens(PROMPT)

    with torch.no_grad():
        baseline_logits = model(tokens)
        baseline_logit = baseline_logits[0, -1, target_id].item()

        ablated_logits = model.run_with_hooks(
            tokens, fwd_hooks=[(HOOK_NAME, zero_ablation_hook)]
        )
        ablated_logit = ablated_logits[0, -1, target_id].item()

    effect_size = baseline_logit - ablated_logit

    print()
    print(f"Prompt:                  {PROMPT!r}")
    print(f"Target continuation:     {TARGET_TOKEN!r}")
    print(f"Hypothesis:              layer {ABLATE_LAYER}'s MLP ({HOOK_NAME}) is causally")
    print("                          responsible for retrieving this fact")
    print()
    print(f"Baseline logit for {TARGET_TOKEN!r}:  {baseline_logit:.3f}")
    print(f"Ablated logit for {TARGET_TOKEN!r}:   {ablated_logit:.3f}")
    print(f"Effect size (drop):            {effect_size:.3f}")
    print()
    if effect_size > 1.0:
        print(f"Result: ablating layer {ABLATE_LAYER}'s MLP substantially reduces the model's")
        print(f"confidence in {TARGET_TOKEN!r} — evidence the hypothesis is at least partly right.")
    else:
        print(f"Result: ablating layer {ABLATE_LAYER}'s MLP has little effect here — the fact")
        print("is likely represented elsewhere (a different layer, or attention rather")
        print("than MLP). That's a real finding too: it rules the hypothesis out.")


if __name__ == "__main__":
    main()
