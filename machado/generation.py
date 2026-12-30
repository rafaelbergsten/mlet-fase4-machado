"""Text generation with sampling settings, in batch for evaluation and streamed for the app."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass
from threading import Thread

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase, TextIteratorStreamer


@dataclass(frozen=True)
class GenerationSettings:
    """Sampling parameters exposed in the playground."""

    max_new_tokens: int = 160
    temperature: float = 0.8
    top_p: float = 0.95
    top_k: int = 50
    repetition_penalty: float = 1.15
    seed: int = 42

    def as_dict(self) -> dict:
        """Plain dictionary, for metadata files and tables."""
        return asdict(self)


def _generate_kwargs(settings: GenerationSettings, tokenizer: PreTrainedTokenizerBase) -> dict:
    return {
        "do_sample": True,
        "max_new_tokens": settings.max_new_tokens,
        "temperature": settings.temperature,
        "top_p": settings.top_p,
        "top_k": settings.top_k,
        "repetition_penalty": settings.repetition_penalty,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "bos_token_id": tokenizer.bos_token_id,
    }


def encode_prompt(tokenizer: PreTrainedTokenizerBase, prompt: str) -> list[int]:
    """Token ids of a prompt in the training format: BOS followed by the text."""
    return [tokenizer.bos_token_id, *tokenizer(prompt, add_special_tokens=False)["input_ids"]]


def _continuation(
    tokenizer: PreTrainedTokenizerBase, prompt_ids: list[int], output_ids: list[int]
) -> str:
    prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)
    full_text = tokenizer.decode(output_ids, skip_special_tokens=True)
    return full_text[len(prompt_text) :]


@torch.no_grad()
def generate_batch(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompts: list[str],
    settings: GenerationSettings,
) -> list[str]:
    """Continue several prompts at once (left padding) and return only the new text."""
    model.eval()
    encoded = [encode_prompt(tokenizer, prompt) for prompt in prompts]
    width = max(len(ids) for ids in encoded)
    input_ids = torch.full((len(encoded), width), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros((len(encoded), width), dtype=torch.long)
    for row, ids in enumerate(encoded):
        input_ids[row, width - len(ids) :] = torch.tensor(ids)
        attention[row, width - len(ids) :] = 1
    torch.manual_seed(settings.seed)
    output = model.generate(
        input_ids=input_ids.to(model.device),
        attention_mask=attention.to(model.device),
        **_generate_kwargs(settings, tokenizer),
    )
    return [
        _continuation(tokenizer, ids, [*ids, *output[row, width:].tolist()])
        for row, ids in enumerate(encoded)
    ]


def generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    settings: GenerationSettings,
) -> str:
    """Continue one prompt and return only the new text."""
    return generate_batch(model, tokenizer, [prompt], settings)[0]


def stream(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    settings: GenerationSettings,
) -> Iterator[str]:
    """Yield the continuation piece by piece while ``model.generate`` runs in a thread.

    The streamer also decodes the prompt, so word boundaries after the prompt keep their
    spaces; the prompt part is skipped before yielding.
    """
    model.eval()
    prompt_ids = encode_prompt(tokenizer, prompt)
    prompt_text = tokenizer.decode(prompt_ids, skip_special_tokens=True)
    streamer = TextIteratorStreamer(tokenizer, skip_prompt=False, skip_special_tokens=True)
    input_ids = torch.tensor([prompt_ids], device=model.device)

    def run() -> None:
        torch.manual_seed(settings.seed)
        with torch.no_grad():
            model.generate(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                streamer=streamer,
                **_generate_kwargs(settings, tokenizer),
            )

    worker = Thread(target=run, daemon=True)
    worker.start()
    received = ""
    emitted = 0
    for piece in streamer:
        received += piece
        visible = received[len(prompt_text) :] if len(received) > len(prompt_text) else ""
        if len(visible) > emitted:
            yield visible[emitted:]
            emitted = len(visible)
    worker.join()
