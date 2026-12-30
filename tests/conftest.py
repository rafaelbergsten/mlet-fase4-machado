import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from machado import corpus, modeling


@pytest.fixture(scope="session")
def raw_records() -> list[dict]:
    return corpus.load_raw()


@pytest.fixture(scope="session")
def prepared(raw_records) -> tuple[dict[str, list[corpus.Document]], dict]:
    return corpus.build_documents(raw_records)


@pytest.fixture(scope="session")
def splits(prepared) -> dict[str, list[corpus.Document]]:
    return prepared[0]


@pytest.fixture(scope="session")
def tokenizer():
    return modeling.load_tokenizer()


@pytest.fixture(scope="session")
def tiny_model(tokenizer) -> LlamaForCausalLM:
    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        max_position_embeddings=1024,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )
    return LlamaForCausalLM(config).eval()
