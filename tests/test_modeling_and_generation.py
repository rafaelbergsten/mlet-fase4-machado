import math

import pytest

from machado import config, corpus, generation, metrics, modeling

SETTINGS = generation.GenerationSettings(max_new_tokens=12, seed=7)


def test_documents_are_wrapped_in_bos_and_eos(tokenizer):
    documents = [
        corpus.Document("A", "A", "Capitu sorriu."),
        corpus.Document("B", "B", "Bentinho calou."),
    ]

    encoded = modeling.tokenize_documents(documents, tokenizer)

    for ids in encoded:
        assert ids[0] == tokenizer.bos_token_id
        assert ids[-1] == tokenizer.eos_token_id


def test_pack_blocks_cuts_fixed_size_blocks_and_drops_the_tail():
    blocks = modeling.pack_blocks([[1, 2, 3], [4, 5, 6, 7]], block_size=3)

    assert blocks == [[1, 2, 3], [4, 5, 6]]


def test_block_dataset_labels_equal_inputs(tokenizer, splits):
    dataset = modeling.block_dataset(splits["test"][:3], tokenizer, block_size=64)

    assert len(dataset) > 0
    assert all(len(row) == 64 for row in dataset["input_ids"])
    assert dataset["input_ids"] == dataset["labels"]


def test_generation_is_reproducible_with_the_same_seed(tiny_model, tokenizer):
    first = generation.generate(tiny_model, tokenizer, "Capitu tinha os olhos", SETTINGS)
    second = generation.generate(tiny_model, tokenizer, "Capitu tinha os olhos", SETTINGS)

    assert first == second
    assert first


def test_streaming_yields_the_same_text_as_generate(tiny_model, tokenizer):
    expected = generation.generate(tiny_model, tokenizer, "Leitor, confesso que", SETTINGS)

    assert (
        "".join(generation.stream(tiny_model, tokenizer, "Leitor, confesso que", SETTINGS))
        == expected
    )


def test_continuation_does_not_repeat_the_prompt(tiny_model, tokenizer):
    prompt = "Naquela tarde de domingo"
    text = generation.generate(tiny_model, tokenizer, prompt, SETTINGS)

    assert not text.startswith(prompt)


def test_batch_generation_returns_one_text_per_prompt(tiny_model, tokenizer):
    outputs = generation.generate_batch(
        tiny_model, tokenizer, ["Capitu", "Era uma vez um homem que"], SETTINGS
    )

    assert len(outputs) == 2
    assert all(isinstance(text, str) and text for text in outputs)


def test_continuation_perplexity_is_finite(tiny_model, tokenizer):
    value = metrics.continuation_perplexity(
        tiny_model, tokenizer, ["Capitu tinha"], [" os olhos de ressaca."]
    )

    assert math.isfinite(value)
    assert value > 1


def test_block_perplexity_of_random_model_is_near_vocabulary_size(tiny_model, tokenizer, splits):
    dataset = modeling.block_dataset(splits["test"][:2], tokenizer, block_size=64)

    assert metrics.block_perplexity(tiny_model, dataset) == pytest.approx(len(tokenizer), rel=0.3)


@pytest.mark.skipif(
    not (config.FINE_TUNED_DIR / "config.json").exists(), reason="fine-tuned weights not available"
)
def test_fine_tuned_model_writes_portuguese_without_copying():
    from machado.originality import NgramIndex

    model = modeling.load_model(str(config.FINE_TUNED_DIR))
    tokenizer = modeling.load_tokenizer(str(config.FINE_TUNED_DIR))
    settings = generation.GenerationSettings(max_new_tokens=80)

    text = generation.generate(model, tokenizer, "Leitor, confesso que", settings)

    assert len(text.split()) > 30
    assert any(word in text.lower().split() for word in ("que", "de", "a", "o"))
    assert NgramIndex.load().report(text).copy_rate < 0.2
