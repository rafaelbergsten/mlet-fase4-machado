"""Quality and diversity metrics for held-out text and for generated continuations."""

import math
from collections import Counter
from typing import TYPE_CHECKING

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from machado import ngrams

if TYPE_CHECKING:
    from datasets import Dataset

IGNORE_INDEX = -100


def distinct_n(texts: list[str], n: int) -> float:
    """Unique word n-grams divided by all word n-grams across a set of texts."""
    grams = [
        tuple(tokens[i : i + n])
        for tokens in map(ngrams.words, texts)
        for i in range(len(tokens) - n + 1)
    ]
    return len(set(grams)) / len(grams) if grams else 0.0


def repetition_rate(text: str, n: int = 4) -> float:
    """Share of a text's word n-grams that repeat an n-gram seen earlier in the same text."""
    tokens = ngrams.words(text)
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    if not grams:
        return 0.0
    counts = Counter(grams)
    return sum(count - 1 for count in counts.values()) / len(grams)


@torch.no_grad()
def block_perplexity(model: PreTrainedModel, dataset: "Dataset", batch_size: int = 8) -> float:
    """Perplexity of a model over packed token blocks: exp of the mean next-token loss."""
    model.eval()
    device = model.device
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(dataset), batch_size):
        batch = torch.tensor(dataset[start : start + batch_size]["input_ids"], device=device)
        loss = model(input_ids=batch, labels=batch).loss
        predicted = batch.shape[0] * (batch.shape[1] - 1)
        total_loss += loss.item() * predicted
        total_tokens += predicted
    return math.exp(total_loss / total_tokens)


@torch.no_grad()
def continuation_perplexity(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    continuations: list[str],
    batch_size: int = 8,
) -> float:
    """Perplexity of each continuation given its prompt, pooled over all continuation tokens.

    Used with an independent judge model: lower means the judge finds the text more fluent.
    """
    model.eval()
    device = model.device
    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(prompts), batch_size):
        rows = []
        for prompt, continuation in zip(
            prompts[start : start + batch_size],
            continuations[start : start + batch_size],
            strict=True,
        ):
            prompt_ids = [
                tokenizer.bos_token_id,
                *tokenizer(prompt, add_special_tokens=False)["input_ids"],
            ]
            full_ids = [
                tokenizer.bos_token_id,
                *tokenizer(prompt + continuation, add_special_tokens=False)["input_ids"],
            ]
            labels = [IGNORE_INDEX] * len(prompt_ids) + full_ids[len(prompt_ids) :]
            rows.append((full_ids, labels))
        width = max(len(ids) for ids, _ in rows)
        input_ids = torch.full((len(rows), width), tokenizer.pad_token_id, device=device)
        label_ids = torch.full((len(rows), width), IGNORE_INDEX, device=device)
        attention = torch.zeros((len(rows), width), dtype=torch.long, device=device)
        for row, (ids, labels) in enumerate(rows):
            input_ids[row, : len(ids)] = torch.tensor(ids, device=device)
            label_ids[row, : len(labels)] = torch.tensor(labels, device=device)
            attention[row, : len(ids)] = 1
        logits = model(input_ids=input_ids, attention_mask=attention).logits[:, :-1].float()
        targets = label_ids[:, 1:]
        losses = torch.nn.functional.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            targets.reshape(-1),
            ignore_index=IGNORE_INDEX,
            reduction="sum",
        )
        total_loss += losses.item()
        total_tokens += int((targets != IGNORE_INDEX).sum())
    return math.exp(total_loss / total_tokens) if total_tokens else float("nan")
