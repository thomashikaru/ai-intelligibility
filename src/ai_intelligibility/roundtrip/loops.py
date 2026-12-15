"""Repetition loops in round-trip translations.

A translator sometimes gets stuck repeating itself: "No, no!" comes back as twenty
"no"s, "it costs extra" until the output runs out. A loop is a phrase of 1 to `NMAX`
words repeated back to back at least `MIN_REPEATS` times in the round trip, more times
than in the original. A phrase made only of the inline-code placeholder X ("X, X, X", a
list of code spans) does not count.

Rule (the paper's): a sentence whose round trip loops in *any* of the translations is
left out of *every* version of its document (the original and each round trip), so the
comparison stays matched sentence for sentence. Two repeats are ordinary English ("I
know, I know"), three are mostly an embellished exclamation ("No, no, no!"), and four
or more were loops in every example read; 3 vs 4 changes little.
"""
from __future__ import annotations

import re

import pandas as pd

NMAX = 10
MIN_REPEATS = 4
_WORD = re.compile(r"[A-Za-z0-9']+|X")
SENT_KEYS = ["run_id", "turn_idx", "sentence_id"]


def max_repeats(text: str, nmax: int = NMAX) -> int:
    """The most times any phrase of 1..nmax words occurs back to back in `text`
    (words lower-cased, punctuation ignored; X-only phrases skipped). 1 = no repeat."""
    w = [t.lower() for t in _WORD.findall(text)]
    best = 1
    for n in range(1, nmax + 1):
        i = 0
        while i + n <= len(w):
            k = 1
            while i + (k + 1) * n <= len(w) and w[i + k * n:i + (k + 1) * n] == w[i:i + n]:
                k += 1
            if k > best and any(x != "x" for x in w[i:i + n]):
                best = k
            i += (k - 1) * n if k > 1 else 1
    return best


def is_loop(source: str, back: str, min_repeats: int = MIN_REPEATS) -> bool:
    r = max_repeats(back)
    return r >= min_repeats and r > max_repeats(source)


def loop_sentences(translations: pd.DataFrame) -> pd.DataFrame:
    """The sentence keys of the rows of a `translations.parquet` whose round trip loops."""
    hit = [is_loop(s, b) for s, b in zip(translations["text"], translations["back"])]
    return translations.loc[hit, SENT_KEYS].reset_index(drop=True)
