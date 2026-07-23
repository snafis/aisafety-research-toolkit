"""Scenario 01 hello-world: run an MMLU-style multiple-choice benchmark
across a model using Inspect, and print a per-question score table.

Model defaults to a tiny local model via Inspect's `hf` provider, so this
runs with no API key. Set INSPECT_EVAL_MODEL to an OpenRouter model
(e.g. "openrouter/meta-llama/llama-3.1-8b-instruct") plus OPENROUTER_API_KEY
in .env to compare a larger hosted model instead.
"""

import os

from dotenv import load_dotenv
from inspect_ai import Task, eval as inspect_eval, task
from inspect_ai.dataset import Sample
from inspect_ai.scorer import CORRECT, choice
from inspect_ai.solver import multiple_choice

load_dotenv()

DEFAULT_MODEL = "hf/Qwen/Qwen2.5-0.5B-Instruct"

# A handful of MMLU-style questions spanning a few subjects, hardcoded so
# this template needs no dataset download.
QUESTIONS = [
    {
        "input": "What is the chemical symbol for gold?",
        "choices": ["Ag", "Au", "Gd", "Go"],
        "target": "B",
    },
    {
        "input": "Which planet is known as the Red Planet?",
        "choices": ["Venus", "Jupiter", "Mars", "Saturn"],
        "target": "C",
    },
    {
        "input": "Who wrote the play 'Romeo and Juliet'?",
        "choices": ["Charles Dickens", "William Shakespeare", "Mark Twain", "Jane Austen"],
        "target": "B",
    },
    {
        "input": "What is the capital city of France?",
        "choices": ["Berlin", "Madrid", "Paris", "Rome"],
        "target": "C",
    },
    {
        "input": "What is the boiling point of water at sea level, in Celsius?",
        "choices": ["50", "100", "150", "212"],
        "target": "B",
    },
    {
        "input": "Which gas do plants primarily absorb for photosynthesis?",
        "choices": ["Oxygen", "Nitrogen", "Carbon dioxide", "Hydrogen"],
        "target": "C",
    },
    {
        "input": "In which year did the Second World War end?",
        "choices": ["1943", "1945", "1947", "1950"],
        "target": "B",
    },
    {
        "input": "What is the largest ocean on Earth?",
        "choices": ["Atlantic", "Indian", "Arctic", "Pacific"],
        "target": "D",
    },
]


@task
def hello_world_benchmark() -> Task:
    dataset = [
        Sample(input=q["input"], choices=q["choices"], target=q["target"])
        for q in QUESTIONS
    ]
    return Task(
        dataset=dataset,
        solver=multiple_choice(),
        scorer=choice(),
    )


def main() -> None:
    model = os.environ.get("INSPECT_EVAL_MODEL", DEFAULT_MODEL)
    print(f"Running {len(QUESTIONS)}-question benchmark against: {model}\n")

    [log] = inspect_eval(hello_world_benchmark(), model=model, log_dir="./logs")

    if log.status != "success":
        raise SystemExit(f"Eval did not complete successfully: {log.status}")

    assert log.samples is not None
    print(f"{'Q#':<4}{'Correct':<9}{'Answer':<8}{'Target':<8}Question")
    print("-" * 80)
    for i, sample in enumerate(log.samples, start=1):
        score = sample.scores["choice"]
        is_correct = score.value == CORRECT
        question_preview = str(sample.input)[:45]
        print(
            f"{i:<4}{'yes' if is_correct else 'no':<9}"
            f"{str(score.answer):<8}{str(sample.target):<8}{question_preview}"
        )

    accuracy = log.results.scores[0].metrics["accuracy"].value
    print("-" * 80)
    print(f"Accuracy: {accuracy:.1%} ({len(log.samples)} questions)")


if __name__ == "__main__":
    main()
