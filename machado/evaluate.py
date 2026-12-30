"""Evaluate the fine-tuned model against the base model and pick the playground's default sampling settings.

1. Perplexity on held-out works (validation and test splits) for both models.
2. A sampling grid on validation prompts, scored by an independent judge model (Tucano-630m),
   by repetition, by lexical diversity and by verbatim copies from the training corpus.
   The default settings are the ones whose judge perplexity is closest to Machado's own text.
3. The base and fine-tuned models compared with those settings on test prompts.
"""

import gc
import itertools
import json
import logging
import math
from dataclasses import dataclass, replace
from statistics import mean

import torch

from machado import config, corpus, generation, metrics, modeling, playground
from machado.originality import NgramIndex

logger = logging.getLogger(__name__)

PROMPT_WORDS = 25
COMPARED_WORDS = 100
PARAGRAPH_MIN_CHARS = 200
SEEDS = (42, 43)
TEMPERATURES = (0.5, 0.7, 0.9, 1.1)
REPETITION_PENALTIES = (1.0, 1.15, 1.3)
TOP_P = 0.95
TOP_K = 50
MAX_NEW_TOKENS = 160
MAX_COPY_RATE = 0.01
REPETITION_MARGIN = 0.02
BATCH = 20

SHOWCASE_PROMPTS = tuple(example.text for example in playground.EXAMPLES)


@dataclass(frozen=True)
class Prompt:
    """Opening words of a held-out text and the words that really follow them."""

    title: str
    text: str
    reference: str


def build_prompts(documents: list[corpus.Document]) -> list[Prompt]:
    """One prompt per document: the first 25 words of its first long paragraph."""
    prompts = []
    for document in documents:
        paragraph = next(
            (block for block in document.text.split("\n") if len(block) >= PARAGRAPH_MIN_CHARS),
            None,
        )
        if paragraph is None:
            continue
        start = document.text.index(paragraph)
        tokens = document.text[start:].split()
        prompts.append(
            Prompt(
                title=document.title,
                text=" ".join(tokens[:PROMPT_WORDS]),
                reference=" " + " ".join(tokens[PROMPT_WORDS : PROMPT_WORDS + COMPARED_WORDS]),
            )
        )
    return prompts


def truncate_words(text: str, limit: int = COMPARED_WORDS) -> str:
    """Keep the first ``limit`` whitespace-separated words so every text is scored at the same length."""
    return " " + " ".join(text.split()[:limit])


def score_texts(
    prompts: list[Prompt],
    continuations: list[str],
    judge: torch.nn.Module,
    tokenizer,
    index: NgramIndex,
) -> dict:
    """Judge perplexity, repetition, diversity and copying for continuations of the given prompts."""
    prompt_texts = [
        prompt.text for _ in range(len(continuations) // len(prompts)) for prompt in prompts
    ]
    trimmed = [truncate_words(text) for text in continuations]
    reports = [index.report(text) for text in trimmed]
    return {
        "judge_perplexity": metrics.continuation_perplexity(
            judge, tokenizer, prompt_texts, trimmed
        ),
        "repetition_rate": mean(metrics.repetition_rate(text) for text in trimmed),
        "distinct_2": metrics.distinct_n(trimmed, 2),
        "copy_rate": mean(report.copy_rate for report in reports),
        "longest_copied_words": max(report.longest_copied_words for report in reports),
        "mean_words": mean(len(text.split()) for text in trimmed),
    }


def sample(
    model, tokenizer, prompts: list[Prompt], settings: generation.GenerationSettings
) -> list[str]:
    """Generate one continuation per prompt for every seed, in seed-major order."""
    outputs: list[str] = []
    for seed in SEEDS:
        seeded = replace(settings, seed=seed)
        for start in range(0, len(prompts), BATCH):
            batch = [prompt.text for prompt in prompts[start : start + BATCH]]
            outputs.extend(generation.generate_batch(model, tokenizer, batch, seeded))
    return outputs


def select_settings(grid: list[dict], reference: dict) -> dict:
    """Closest judge perplexity to Machado's text among settings that neither loop nor copy."""
    allowed = [
        row
        for row in grid
        if row["copy_rate"] <= MAX_COPY_RATE
        and row["repetition_rate"] <= reference["repetition_rate"] + REPETITION_MARGIN
    ]
    candidates = allowed or grid
    return min(
        candidates,
        key=lambda row: abs(
            math.log(row["judge_perplexity"]) - math.log(reference["judge_perplexity"])
        ),
    )


def free(*models: torch.nn.Module) -> None:
    """Release model memory between stages; the 630m judge and two 160m models do not fit together on 16 GB."""
    for model in models:
        model.to("cpu")
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def run() -> dict:
    device = modeling.best_device()
    tokenizer = modeling.load_tokenizer()
    index = NgramIndex.load()
    validation_documents = corpus.load_split("validation")
    test_documents = corpus.load_split("test")

    base = modeling.load_model().to(device)
    tuned = modeling.load_model(str(config.FINE_TUNED_DIR)).to(device)

    heldout = {}
    for split, documents in (("validation", validation_documents), ("test", test_documents)):
        dataset = modeling.block_dataset(documents, tokenizer)
        heldout[split] = {
            "base": metrics.block_perplexity(base, dataset),
            "fine_tuned": metrics.block_perplexity(tuned, dataset),
            "tokens": len(dataset) * config.BLOCK_SIZE,
        }
        logger.info("held-out %s perplexity: %s", split, heldout[split])

    validation_prompts = build_prompts(validation_documents)
    test_prompts = build_prompts(test_documents)
    grid_settings = [
        generation.GenerationSettings(
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=temperature,
            top_p=TOP_P,
            top_k=TOP_K,
            repetition_penalty=penalty,
        )
        for temperature, penalty in itertools.product(TEMPERATURES, REPETITION_PENALTIES)
    ]
    grid_outputs = {
        settings: sample(tuned, tokenizer, validation_prompts, settings)
        for settings in grid_settings
    }
    free(base)

    judge = modeling.load_model(config.JUDGE_MODEL_ID, config.JUDGE_MODEL_REVISION).to(device)
    judge_tokenizer = modeling.load_tokenizer(config.JUDGE_MODEL_ID, config.JUDGE_MODEL_REVISION)
    validation_reference = score_texts(
        validation_prompts,
        [prompt.reference for prompt in validation_prompts],
        judge,
        judge_tokenizer,
        index,
    )
    grid = []
    for settings, outputs in grid_outputs.items():
        row = {
            "temperature": settings.temperature,
            "repetition_penalty": settings.repetition_penalty,
            **score_texts(validation_prompts, outputs, judge, judge_tokenizer, index),
        }
        grid.append(row)
        logger.info("grid %s", row)
    chosen_row = select_settings(grid, validation_reference)
    chosen = generation.GenerationSettings(
        max_new_tokens=MAX_NEW_TOKENS,
        temperature=chosen_row["temperature"],
        top_p=TOP_P,
        top_k=TOP_K,
        repetition_penalty=chosen_row["repetition_penalty"],
    )
    logger.info("chosen settings: %s", chosen)
    free(judge)

    base.to(device)
    test_outputs = {
        "base": sample(base, tokenizer, test_prompts, chosen),
        "fine_tuned": sample(tuned, tokenizer, test_prompts, chosen),
    }
    showcase = [
        {
            "prompt": prompt,
            "base": generation.generate(base, tokenizer, prompt, chosen),
            "fine_tuned": generation.generate(tuned, tokenizer, prompt, chosen),
        }
        for prompt in SHOWCASE_PROMPTS
    ]
    test_examples = [
        {
            "title": prompt.title,
            "prompt": prompt.text,
            "reference": prompt.reference,
            "base": test_outputs["base"][position],
            "fine_tuned": test_outputs["fine_tuned"][position],
        }
        for position, prompt in enumerate(test_prompts[:5])
    ]
    free(base, tuned)

    judge.to(device)
    comparison = {
        "machado": score_texts(
            test_prompts,
            [prompt.reference for prompt in test_prompts],
            judge,
            judge_tokenizer,
            index,
        ),
        "base": score_texts(test_prompts, test_outputs["base"], judge, judge_tokenizer, index),
        "fine_tuned": score_texts(
            test_prompts, test_outputs["fine_tuned"], judge, judge_tokenizer, index
        ),
    }
    free(judge)
    logger.info("test comparison: %s", comparison)
    return {
        "heldout_perplexity": heldout,
        "validation_reference": validation_reference,
        "grid": grid,
        "chosen_settings": chosen.as_dict(),
        "test_comparison": comparison,
        "prompts": {
            "validation": len(validation_prompts),
            "test": len(test_prompts),
            "seeds": list(SEEDS),
        },
        "showcase": showcase,
        "test_examples": test_examples,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    results = run()
    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.REPORTS_DIR / "evaluation.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
