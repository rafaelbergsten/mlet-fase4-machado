import numpy as np
import pytest

from machado import config, metrics
from machado.originality import NgramIndex, highlight_copied

SOURCE = (
    "Não tive filhos, não transmiti a nenhuma criatura o legado da nossa miséria. "
    "Uma noite destas, vindo da cidade para o Engenho Novo, encontrei no trem um rapaz do bairro."
)


@pytest.fixture
def index() -> NgramIndex:
    return NgramIndex.build([SOURCE])


def test_text_copied_from_the_corpus_is_fully_flagged(index):
    report = index.report("não transmiti a nenhuma criatura o legado da nossa miséria")

    assert report.copy_rate == 1.0
    assert report.longest_copied_words == 10
    assert all(report.copied_word_mask)


def test_new_text_is_original(index):
    report = index.report(
        "O conselheiro abriu a janela e olhou a chuva que caía sobre a Rua do Ouvidor."
    )

    assert report.copied_ngrams == 0
    assert report.longest_copied_words == 0
    assert report.copy_rate == 0.0


def test_partial_copy_marks_only_the_copied_words(index):
    text = "Ele disse que vindo da cidade para o Engenho Novo encontrei no trem e depois saiu."
    report = index.report(text)

    copied_words = [
        word for word, flag in zip(text.split(), report.copied_word_mask, strict=False) if flag
    ]
    assert copied_words[0] == "vindo"
    assert report.longest_copied_words == 10
    assert 0 < report.copy_rate < 1


def test_matching_ignores_case_and_punctuation(index):
    assert index.report("NÃO TIVE FILHOS... não transmiti, a nenhuma criatura!").copy_rate == 1.0


def test_short_text_has_no_ngrams(index):
    report = index.report("Capitu sorriu.")

    assert report.ngrams == 0
    assert report.copy_rate == 0.0


def test_highlight_escapes_html_and_marks_copies(index):
    text = "<b>x</b> não transmiti a nenhuma criatura o legado da nossa"
    html = highlight_copied(text, index.report(text))

    assert "&lt;b&gt;" in html
    assert "<mark>legado</mark>" in html
    assert "<mark>x</mark>" not in html


def test_index_round_trips_through_disk(index, tmp_path):
    path = tmp_path / "index.npy"
    index.save(path)

    assert np.array_equal(NgramIndex.load(path).hashes, index.hashes)


def test_saved_training_index_flags_training_text(splits):
    index = NgramIndex.load(config.NGRAM_INDEX_PATH)
    train_text = splits["train"][0].text[:500].rsplit(" ", 1)[0]
    test_text = splits["test"][0].text[:500].rsplit(" ", 1)[0]

    assert index.report(train_text).copy_rate == 1.0
    assert index.report(test_text).copy_rate < 0.05


def test_distinct_n_counts_unique_ngrams():
    assert metrics.distinct_n(["a b c", "a b d"], 2) == pytest.approx(3 / 4)
    assert metrics.distinct_n(["a"], 2) == 0.0


def test_repetition_rate_detects_loops():
    looping = "e ele disse que sim " * 5
    fresh = "o conselheiro abriu a janela e viu a chuva cair devagar sobre a rua"

    assert metrics.repetition_rate(looping) > 0.7
    assert metrics.repetition_rate(fresh) == 0.0
