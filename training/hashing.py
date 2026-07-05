"""Canonical text normalization + hashed char-n-gram feature extraction.

This module is the single source of truth for how text is turned into
model features. It is deliberately written using only primitives that are
trivial to reproduce byte-for-byte in Kotlin (no locale-sensitive string
ops, no library-specific hashing): lowercase, NFKD unicode normalization,
a fixed leetspeak substitution table, and FNV-1a 32-bit hashing.

The Kotlin port lives at
profanitydetector/src/main/kotlin/io/github/vishnuch99/profanitydetector/TextNormalizer.kt
and HashedNGramScorer.kt. Any change here must be mirrored there, and
`generate_golden_tests.py` + the Kotlin golden-file test exist specifically
to catch drift between the two.
"""

from __future__ import annotations

import math
import unicodedata

N_FEATURES = 2 ** 18  # fixed hash space; model size does not depend on vocab size
NGRAM_MIN = 3
NGRAM_MAX = 5
CONTEXT_WEIGHT = 0.3  # how much earlier `context` strings count vs. the target text

_LEETSPEAK_MAP = str.maketrans({
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "@": "a",
    "$": "s",
})

_FNV_OFFSET_BASIS = 0x811C9DC5
_FNV_PRIME = 0x01000193
_MASK_32 = 0xFFFFFFFF


def normalize(text: str) -> str:
    """Lowercase, fold accents away, collapse elongated runs, undo leetspeak."""
    text = text.lower()
    # NFKD decompose then drop combining marks (Mn) to fold accents: "café" -> "cafe"
    text = "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if unicodedata.category(ch) != "Mn"
    )
    text = text.translate(_LEETSPEAK_MAP)
    text = _collapse_repeats(text)
    return text


def _collapse_repeats(text: str) -> str:
    """"shiiiit" -> "shiit", "soooo" -> "soo": cap runs of the same char at 2."""
    out: list[str] = []
    run_char = ""
    run_len = 0
    for ch in text:
        if ch == run_char:
            run_len += 1
        else:
            run_char = ch
            run_len = 1
        if run_len <= 2:
            out.append(ch)
    return "".join(out)


def char_ngrams(text: str) -> list[str]:
    """char_wb-style n-grams: each whitespace token padded with one boundary
    space on each side, then every substring of length 3..5 within it."""
    ngrams: list[str] = []
    for token in text.split():
        padded = f" {token} "
        length = len(padded)
        for n in range(NGRAM_MIN, NGRAM_MAX + 1):
            if length < n:
                continue
            for i in range(length - n + 1):
                ngrams.append(padded[i:i + n])
    return ngrams


def fnv1a_32(s: str) -> int:
    h = _FNV_OFFSET_BASIS
    for b in s.encode("utf-8"):
        h ^= b
        h = (h * _FNV_PRIME) & _MASK_32
    return h


def hash_bucket(ngram: str, n_features: int = N_FEATURES) -> int:
    return fnv1a_32(ngram) % n_features


def bucket_counts(text: str) -> dict[int, int]:
    """Normalize + extract n-grams + hash -> {bucket: count} for one string."""
    counts: dict[int, int] = {}
    for ngram in char_ngrams(normalize(text)):
        b = hash_bucket(ngram)
        counts[b] = counts.get(b, 0) + 1
    return counts


def logit_for_text(text: str, coef, intercept: float) -> float:
    """Raw (pre-sigmoid) log-odds score for a single string."""
    z = float(intercept)
    for bucket, count in bucket_counts(text).items():
        z += float(coef[bucket]) * count
    return z


def score(text: str, contexts: list[str], coef, intercept: float) -> float:
    """Combine target text + optional context strings into one confidence.

    Context strings contribute their own logit at CONTEXT_WEIGHT, summed with
    the target text's logit before the single final sigmoid — this keeps the
    combination in additive log-odds space rather than averaging
    probabilities, which is what the underlying linear model actually models.
    """
    z = logit_for_text(text, coef, intercept)
    for c in contexts:
        z += CONTEXT_WEIGHT * logit_for_text(c, coef, intercept)
    return 1.0 / (1.0 + math.exp(-z))
