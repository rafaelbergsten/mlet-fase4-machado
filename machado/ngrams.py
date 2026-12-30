"""Word n-gram hashing shared by deduplication, originality checks and diversity metrics."""

import hashlib
import re

WORD = re.compile(r"\w+")


def words(text: str) -> list[str]:
    """Lower-cased word tokens, ignoring punctuation."""
    return WORD.findall(text.lower())


def hash_words(window: list[str]) -> int:
    """Stable signed 64-bit hash of a word window, identical across processes and machines."""
    digest = hashlib.blake2b(" ".join(window).encode(), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=True)


def ngram_hashes(tokens: list[str], n: int) -> list[int]:
    """Hash of every n-gram, in order: position i covers tokens[i : i + n]."""
    return [hash_words(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
