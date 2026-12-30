"""Check generated text against the training corpus: which 8-word sequences were copied verbatim."""

import html
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from machado import config, ngrams

WORD_SPAN = re.compile(r"\w+")


@dataclass(frozen=True)
class OriginalityReport:
    """How much of a text reproduces word sequences that exist in the training corpus."""

    words: int
    ngrams: int
    copied_ngrams: int
    longest_copied_words: int
    copied_word_mask: tuple[bool, ...]

    @property
    def copy_rate(self) -> float:
        """Share of the text's n-grams found verbatim in the training corpus."""
        return self.copied_ngrams / self.ngrams if self.ngrams else 0.0


class NgramIndex:
    """Sorted set of hashed word n-grams from the training split."""

    def __init__(self, hashes: np.ndarray, n: int = config.ORIGINALITY_NGRAM) -> None:
        self.hashes = np.unique(np.asarray(hashes, dtype=np.int64))
        self.n = n

    @classmethod
    def build(cls, texts: Iterable[str], n: int = config.ORIGINALITY_NGRAM) -> "NgramIndex":
        """Index every n-gram of the given texts."""
        collected: list[int] = []
        for text in texts:
            collected.extend(ngrams.ngram_hashes(ngrams.words(text), n))
        return cls(np.array(collected, dtype=np.int64), n)

    @classmethod
    def load(
        cls, path: Path = config.NGRAM_INDEX_PATH, n: int = config.ORIGINALITY_NGRAM
    ) -> "NgramIndex":
        """Load an index saved with :meth:`save`."""
        return cls(np.load(path), n)

    def save(self, path: Path = config.NGRAM_INDEX_PATH) -> None:
        """Write the sorted hashes as a NumPy array."""
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, self.hashes)

    def __len__(self) -> int:
        return len(self.hashes)

    def contains(self, hashes: list[int]) -> np.ndarray:
        """Boolean mask telling which hashes are in the index."""
        if not hashes or len(self.hashes) == 0:
            return np.zeros(len(hashes), dtype=bool)
        query = np.asarray(hashes, dtype=np.int64)
        positions = np.searchsorted(self.hashes, query)
        positions = np.minimum(positions, len(self.hashes) - 1)
        return self.hashes[positions] == query

    def report(self, text: str) -> OriginalityReport:
        """Mark the words of ``text`` that belong to an n-gram copied from the corpus."""
        tokens = ngrams.words(text)
        copied = self.contains(ngrams.ngram_hashes(tokens, self.n))
        mask = np.zeros(len(tokens), dtype=bool)
        longest = run = 0
        for position, is_copied in enumerate(copied):
            if is_copied:
                mask[position : position + self.n] = True
                run += 1
                longest = max(longest, run + self.n - 1)
            else:
                run = 0
        return OriginalityReport(
            words=len(tokens),
            ngrams=len(copied),
            copied_ngrams=int(copied.sum()),
            longest_copied_words=longest,
            copied_word_mask=tuple(bool(flag) for flag in mask),
        )


def highlight_copied(text: str, report: OriginalityReport) -> str:
    """Return HTML-escaped text with words copied from the corpus wrapped in <mark>."""
    pieces: list[str] = []
    cursor = 0
    for index, match in enumerate(WORD_SPAN.finditer(text)):
        pieces.append(html.escape(text[cursor : match.start()]))
        word = html.escape(match.group())
        copied = index < len(report.copied_word_mask) and report.copied_word_mask[index]
        pieces.append(f"<mark>{word}</mark>" if copied else word)
        cursor = match.end()
    pieces.append(html.escape(text[cursor:]))
    return "".join(pieces).replace("\n", "<br>")


def build_index() -> NgramIndex:
    """Index the training split and save it for the app."""
    from machado import corpus

    index = NgramIndex.build(document.text for document in corpus.load_split("train"))
    index.save()
    return index


if __name__ == "__main__":
    build_index()
