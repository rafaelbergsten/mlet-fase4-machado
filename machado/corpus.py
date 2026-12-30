"""Load, clean, deduplicate and split the Machado de Assis corpus by work."""

import hashlib
import json
import logging
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import Path

from machado import config, ngrams

logger = logging.getLogger(__name__)

WIKISOURCE_PREFIX = "Wikisource"
PROSE_LINE_MIN_CHARS = 100
PROSE_SHARE_MIN = 0.7
MARKUP_TAIL_MIN_CHARS = 40
DUPLICATE_CONTAINMENT_MIN = 0.5
DEDUP_NGRAM = 8
HOLDOUT_SHARE = 0.05
HOLDOUT_MAX_WORK_SHARE = 0.02
MIN_TEXT_CHARS = 200
WRAPPED_LOWERCASE_SHARE = 0.3

CP1252_LEFTOVERS = str.maketrans(
    {
        "\x91": "\u2018",
        "\x92": "\u2019",
        "\x93": "\u201c",
        "\x94": "\u201d",
        "\x96": "\u2013",
        "\x97": "\u2014",
        "\xa0": " ",
        "\u2003": " ",
        "\u2009": " ",
    }
)
MATH_ALPHANUMERIC = re.compile("[\U0001d400-\U0001d7ff]")
SPACES = re.compile(r"[ \t]+")
BLANK_LINES = re.compile(r"\n{3,}")
PARAGRAPH_BREAK = re.compile(r"\n\s*\n")
LINE_BREAK = re.compile(r"\s*\n\s*")
LEADING_QUOTES = '\u2014\u2013 \u00ab"\u201c('


@dataclass(frozen=True)
class Document:
    """One Wikisource page: a short story, a chapter, a chronicle or an essay."""

    title: str
    work: str
    text: str


def load_raw(path: Path = config.RAW_CORPUS_PATH) -> list[dict]:
    """Read the raw JSONL corpus as published on the Hugging Face Hub."""
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def work_of(title: str) -> str:
    """Return the work a page belongs to: chapters share the title before the first slash."""
    return title.split("/")[0].strip()


def _strip_markup_line(line: str) -> str | None:
    if "|" not in line and "{{" not in line and "}}" not in line:
        return line
    tail = re.split(r"\||\}\}", line)[-1].strip()
    return tail if len(tail) >= MARKUP_TAIL_MIN_CHARS else None


def _continues_in_lowercase(line: str) -> bool:
    first = line.lstrip(LEADING_QUOTES)[:1]
    return first.isalpha() and first.islower()


def unwrap_hard_breaks(text: str) -> str:
    """Join lines broken mid-sentence by scanned editions back into paragraphs.

    A block is treated as wrapped prose when at least 30% of its lines continue in lowercase;
    verse of the period starts every line with a capital and stays as it is.
    """
    blocks = []
    for block in PARAGRAPH_BREAK.split(text):
        lines = [line for line in block.split("\n") if line.strip()]
        continuations = [_continues_in_lowercase(line) for line in lines[1:]]
        if continuations and sum(continuations) / len(continuations) >= WRAPPED_LOWERCASE_SHARE:
            block = LINE_BREAK.sub(" ", block.strip())
        blocks.append(block)
    return "\n\n".join(blocks)


def clean_text(text: str) -> str:
    """Fix encoding leftovers, drop wiki markup residue and normalize whitespace."""
    text = text.translate(CP1252_LEFTOVERS)
    text = MATH_ALPHANUMERIC.sub(lambda match: unicodedata.normalize("NFKC", match.group()), text)
    text = unicodedata.normalize("NFC", text)
    lines = []
    for raw_line in text.split("\n"):
        line = _strip_markup_line(SPACES.sub(" ", raw_line).strip())
        if line is not None:
            lines.append(line)
    return unwrap_hard_breaks(BLANK_LINES.sub("\n\n", "\n".join(lines)).strip())


def prose_share(text: str) -> float:
    """Share of characters that sit in paragraph-length lines; verse and drama score low."""
    lines = [line for line in text.split("\n") if line.strip()]
    total = sum(len(line) for line in lines)
    if total == 0:
        return 0.0
    return sum(len(line) for line in lines if len(line) >= PROSE_LINE_MIN_CHARS) / total


def deduplicate(documents: list[Document]) -> tuple[list[Document], list[Document]]:
    """Keep the longest copy of repeated texts: a page goes when half its 8-grams were already kept."""
    seen: set[int] = set()
    kept, dropped = [], []
    for document in sorted(documents, key=lambda item: (-len(item.text), item.title)):
        grams = set(ngrams.ngram_hashes(ngrams.words(document.text), DEDUP_NGRAM))
        if grams and len(grams & seen) / len(grams) >= DUPLICATE_CONTAINMENT_MIN:
            dropped.append(document)
            continue
        kept.append(document)
        seen |= grams
    return kept, dropped


def _work_rank(work: str) -> str:
    return hashlib.sha256(f"{config.SEED}:{work}".encode()).hexdigest()


def split_by_work(documents: list[Document]) -> dict[str, list[Document]]:
    """Assign whole works to train, validation or test so no work leaks across splits.

    Works are visited in a seeded hash order. Validation and test each take works until
    they hold about 5% of the characters; works larger than 2% of the corpus (the long
    novels) always stay in train.
    """
    chars_by_work: dict[str, int] = {}
    for document in documents:
        chars_by_work[document.work] = chars_by_work.get(document.work, 0) + len(document.text)
    total = sum(chars_by_work.values())
    target = HOLDOUT_SHARE * total
    assignment: dict[str, str] = {}
    filled = {"validation": 0, "test": 0}
    for work in sorted(chars_by_work, key=_work_rank):
        size = chars_by_work[work]
        open_split = next(
            (split for split in ("test", "validation") if filled[split] < target), None
        )
        if open_split is None or size > HOLDOUT_MAX_WORK_SHARE * total:
            assignment[work] = "train"
            continue
        assignment[work] = open_split
        filled[open_split] += size
    splits: dict[str, list[Document]] = {"train": [], "validation": [], "test": []}
    for document in documents:
        splits[assignment[document.work]].append(document)
    for split_documents in splits.values():
        split_documents.sort(key=lambda item: item.title)
    return splits


def build_documents(records: Iterable[dict]) -> tuple[dict[str, list[Document]], dict]:
    """Run the whole preparation and return the splits with a report of every filter."""
    records = list(records)
    wikisource = [record for record in records if record["fonte"].startswith(WIKISOURCE_PREFIX)]
    cleaned = [
        Document(
            title=record["titulo"], work=work_of(record["titulo"]), text=clean_text(record["texto"])
        )
        for record in wikisource
    ]
    long_enough = [document for document in cleaned if len(document.text) >= MIN_TEXT_CHARS]
    prose = [document for document in long_enough if prose_share(document.text) >= PROSE_SHARE_MIN]
    unique, duplicates = deduplicate(prose)
    splits = split_by_work(unique)

    def chars(documents: list[Document]) -> int:
        return sum(len(document.text) for document in documents)

    report = {
        "raw_records": len(records),
        "raw_chars": sum(record["n_caracteres"] for record in records),
        "gutenberg_records_dropped": len(records) - len(wikisource),
        "wikisource_records": len(wikisource),
        "short_pages_dropped": len(cleaned) - len(long_enough),
        "verse_or_drama_pages_dropped": len(long_enough) - len(prose),
        "verse_or_drama_chars_dropped": chars(long_enough) - chars(prose),
        "duplicate_pages_dropped": len(duplicates),
        "duplicate_chars_dropped": chars(duplicates),
        "documents": len(unique),
        "chars": chars(unique),
        "splits": {
            split: {
                "documents": len(documents),
                "works": len({document.work for document in documents}),
                "chars": chars(documents),
            }
            for split, documents in splits.items()
        },
        "holdout_works": {
            split: sorted({document.work for document in splits[split]})
            for split in ("validation", "test")
        },
    }
    return splits, report


def write_splits(splits: dict[str, list[Document]], report: dict) -> None:
    """Persist each split as JSONL plus the preparation report."""
    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for split, documents in splits.items():
        with config.SPLIT_PATHS[split].open("w", encoding="utf-8") as handle:
            for document in documents:
                handle.write(json.dumps(asdict(document), ensure_ascii=False) + "\n")
    config.CORPUS_REPORT_PATH.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def load_split(split: str) -> list[Document]:
    """Read one processed split back as documents."""
    with config.SPLIT_PATHS[split].open(encoding="utf-8") as handle:
        return [Document(**json.loads(line)) for line in handle]


def main() -> None:
    splits, report = build_documents(load_raw())
    write_splits(splits, report)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    summary = {key: value for key, value in report.items() if key != "holdout_works"}
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
