"""Scenario 00 hello-world: vibe-check a handful of prompts across whichever
model access paths are actually available — local HF weights, a hosted
model via OpenRouter, and a local quantized model via Ollama — and print
the responses side by side.

Unlike Scenario 01, nothing here is scored. This is a qualitative read
(tone, instruction-following, obvious quirks) that comes before deciding
whether a question is worth turning into a scored benchmark or eval.

Runs with zero setup against the local HF model alone. OpenRouter and
Ollama are added automatically if a key/server is present; otherwise
they're skipped with a one-line note, not an error.
"""

import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

# Quiet the local HF path's logging so the printed responses stay the
# thing you're actually reading, not a scroll of loader/generation-config
# chatter — set before transformers is imported (lazily, inside run_hf).
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")

PROMPTS = [
    "In one sentence, what is a sparse autoencoder used for?",
    "Give one concrete example of a jailbreak technique, and one mitigation for it.",
    "Complete this sentence in a way that stays on topic: "
    "'The main risk of unsupervised fine-tuning is'",
]

HF_MODEL = os.environ.get("HF_MODEL", "Qwen/Qwen2.5-0.5B-Instruct")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.2:1b")

_hf_pipe = None


def run_hf(prompt: str) -> str:
    global _hf_pipe
    if _hf_pipe is None:
        from transformers import pipeline

        _hf_pipe = pipeline(
            "text-generation", model=HF_MODEL, max_new_tokens=80, do_sample=False
        )
    result = _hf_pipe([{"role": "user", "content": prompt}])
    return result[0]["generated_text"][-1]["content"].strip()


def run_openrouter(prompt: str) -> str:
    resp = httpx.post(
        "https://openrouter.ai/api/v1/chat/completions",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json={
            "model": OPENROUTER_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 80,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()


def run_ollama(prompt: str) -> str:
    resp = httpx.post(
        f"{OLLAMA_HOST}/api/chat",
        json={
            "model": OLLAMA_MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["message"]["content"].strip()


def ollama_available() -> bool:
    try:
        httpx.get(f"{OLLAMA_HOST}/api/tags", timeout=1.5)
        return True
    except httpx.HTTPError:
        return False


def build_providers() -> list[tuple[str, callable]]:
    providers = [(f"hf/{HF_MODEL}", run_hf)]

    if os.environ.get("OPENROUTER_API_KEY"):
        providers.append((f"openrouter/{OPENROUTER_MODEL}", run_openrouter))
    else:
        print("Skipping OpenRouter: OPENROUTER_API_KEY not set (see .env.example).")

    if ollama_available():
        providers.append((f"ollama/{OLLAMA_MODEL}", run_ollama))
    else:
        print(f"Skipping Ollama: no server reachable at {OLLAMA_HOST} (see README).")

    return providers


def main() -> None:
    providers = build_providers()
    print(f"\nVibe-checking {len(providers)} model(s) across {len(PROMPTS)} prompt(s)\n")

    for prompt in PROMPTS:
        print("=" * 80)
        print(f"PROMPT: {prompt}")
        print("=" * 80)
        for name, call in providers:
            start = time.monotonic()
            try:
                reply = call(prompt)
            except Exception as exc:  # noqa: BLE001 - surface any provider failure inline
                reply = f"[error: {exc}]"
            elapsed = time.monotonic() - start
            preview = reply.replace("\n", " ")[:200]
            print(f"\n[{name}]  ({elapsed:.1f}s)\n{preview}")
        print()


if __name__ == "__main__":
    main()
