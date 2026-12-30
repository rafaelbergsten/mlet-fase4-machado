"""Model and tokenizer loading plus the token-block datasets used for training and perplexity."""

from typing import TYPE_CHECKING

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from machado import config
from machado.corpus import Document

if TYPE_CHECKING:
    from datasets import Dataset


def best_device() -> torch.device:
    """Pick Apple MPS or CUDA when available, CPU otherwise."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_tokenizer(
    source: str = config.BASE_MODEL_ID, revision: str | None = None
) -> PreTrainedTokenizerBase:
    """Load the Tucano tokenizer; the fine-tuned model ships the same one."""
    if revision is None and source == config.BASE_MODEL_ID:
        revision = config.BASE_MODEL_REVISION
    return AutoTokenizer.from_pretrained(source, revision=revision)


def load_model(source: str = config.BASE_MODEL_ID, revision: str | None = None) -> PreTrainedModel:
    """Load a causal language model in float32, ready for training or CPU inference."""
    if revision is None and source == config.BASE_MODEL_ID:
        revision = config.BASE_MODEL_REVISION
    return AutoModelForCausalLM.from_pretrained(source, revision=revision, dtype=torch.float32)


def tokenize_documents(
    documents: list[Document], tokenizer: PreTrainedTokenizerBase
) -> list[list[int]]:
    """Encode each document between BOS and EOS so the model learns where texts start and end."""
    encoded = tokenizer([document.text for document in documents], add_special_tokens=False)[
        "input_ids"
    ]
    return [[tokenizer.bos_token_id, *ids, tokenizer.eos_token_id] for ids in encoded]


def pack_blocks(
    token_lists: list[list[int]], block_size: int = config.BLOCK_SIZE
) -> list[list[int]]:
    """Concatenate documents and cut fixed-size blocks, dropping the incomplete tail."""
    stream = [token for tokens in token_lists for token in tokens]
    usable = len(stream) - len(stream) % block_size
    return [stream[start : start + block_size] for start in range(0, usable, block_size)]


def block_dataset(
    documents: list[Document],
    tokenizer: PreTrainedTokenizerBase,
    block_size: int = config.BLOCK_SIZE,
) -> "Dataset":
    """Build a Hugging Face dataset of packed blocks whose labels equal the inputs."""
    from datasets import Dataset

    blocks = pack_blocks(tokenize_documents(documents, tokenizer), block_size)
    return Dataset.from_dict({"input_ids": blocks, "labels": [list(block) for block in blocks]})
