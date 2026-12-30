from machado import corpus, ngrams


def test_clean_text_fixes_cp1252_leftovers_and_spaces():
    cleaned = corpus.clean_text("Olhos d\x92água,\xa0disse  ele: \x93saleta\x94\x97fim")

    assert cleaned == "Olhos d\u2019água, disse ele: \u201csaleta\u201d\u2014fim"


def test_clean_text_drops_markup_lines_but_keeps_long_tails():
    text = "Primeiro parágrafo.\n|página=91\nM. A.|20%\nd|O que vou fazer é indigno, bem o sei; mas é ainda mais cruel."

    assert corpus.clean_text(text).split("\n") == [
        "Primeiro parágrafo.",
        "O que vou fazer é indigno, bem o sei; mas é ainda mais cruel.",
    ]


def test_clean_text_normalizes_math_alphanumerics():
    assert corpus.clean_text("\U0001d49c\U0001d4c2\U0001d452\U0001d4c7") == "Amer"


def test_prose_share_separates_prose_from_verse():
    prose = "Era uma vez um homem que morava numa casa velha da rua do Ouvidor e que passava os dias a ler jornais antigos."
    verse = (
        "Bailando no ar, gemia inquieto vaga-lume:\nQuem me dera que fosse aquella loura estrella"
    )

    assert corpus.prose_share(prose) == 1.0
    assert corpus.prose_share(verse) == 0.0


def test_work_of_groups_chapters_under_the_novel():
    assert corpus.work_of("Dom Casmurro/LXXVIII") == "Dom Casmurro"
    assert corpus.work_of("Missa do galo") == "Missa do galo"


def test_deduplicate_keeps_the_longest_copy():
    long_text = " ".join(f"palavra{i}" for i in range(60))
    documents = [
        corpus.Document("Cópia", "Cópia", long_text[: len(long_text) // 2]),
        corpus.Document("Original", "Original", long_text),
        corpus.Document("Outro", "Outro", " ".join(f"termo{i}" for i in range(30))),
    ]

    kept, dropped = corpus.deduplicate(documents)

    assert {document.title for document in kept} == {"Original", "Outro"}
    assert [document.title for document in dropped] == ["Cópia"]


def test_pipeline_keeps_only_wikisource_prose(prepared):
    _, report = prepared

    assert report["gutenberg_records_dropped"] == 12
    assert report["documents"] == sum(split["documents"] for split in report["splits"].values())
    assert 8_000_000 < report["chars"] < 9_000_000


def test_no_work_appears_in_two_splits(splits):
    works = {
        split: {document.work for document in documents} for split, documents in splits.items()
    }

    assert not works["train"] & works["validation"]
    assert not works["train"] & works["test"]
    assert not works["validation"] & works["test"]


def test_holdout_splits_are_about_five_percent_each(prepared):
    _, report = prepared
    total = report["chars"]

    for split in ("validation", "test"):
        assert 0.04 < report["splits"][split]["chars"] / total < 0.07


def test_holdout_text_is_not_in_train(splits):
    train = {
        gram
        for document in splits["train"]
        for gram in ngrams.ngram_hashes(ngrams.words(document.text), 8)
    }
    for split in ("validation", "test"):
        held = {
            gram
            for document in splits[split]
            for gram in ngrams.ngram_hashes(ngrams.words(document.text), 8)
        }
        assert len(held & train) / len(held) < 0.001


def test_split_is_deterministic(raw_records, splits):
    again, _ = corpus.build_documents(raw_records)

    assert [document.title for document in again["test"]] == [
        document.title for document in splits["test"]
    ]


def test_unwrap_joins_prose_broken_by_scanned_editions():
    wrapped = "Uma noite destas, vindo da cidade para o\nEngenho Novo, encontrei no trem da Central um\nrapaz aqui do bairro, que eu conheço de vista."

    assert corpus.unwrap_hard_breaks(wrapped) == (
        "Uma noite destas, vindo da cidade para o Engenho Novo, encontrei no trem "
        "da Central um rapaz aqui do bairro, que eu conheço de vista."
    )


def test_unwrap_keeps_capitalized_verse():
    verse = "Bailando no ar, gemia inquieto vaga-lume:\n— «Quem me dera que fosse aquella loura estrella,\nQue arde no eterno azul, como uma eterna vela!»"

    assert corpus.unwrap_hard_breaks(verse) == verse


def test_dom_casmurro_is_in_the_training_split(splits):
    titles = {document.title for document in splits["train"]}

    assert "Dom Casmurro/I" in titles
    assert sum(title.startswith("Dom Casmurro/") for title in titles) > 100
