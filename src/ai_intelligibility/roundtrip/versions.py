"""Text versions: a document's original sentences and each of its round trips.

A **version** is a sentence table with the same keys as the original and different
text. `identity` is the original sentence table measured through the same path as the
round trips (a self-check: it must equal the original). A round-trip version is named
`rt:<translator>:<pivot>`, e.g. `rt:nllb:jpn_Jpan`.

A back-translation is put back on one line and its spacing undone where a translator
emits Moses-style tokens ("It 's over ." -> "It's over."). The inline-code placeholder
`X` in a back-translation is every stand-alone `X` of a sentence whose source had one;
where the translator dropped or rewrote it there is none.
"""
from __future__ import annotations

import re

import pandas as pd

ORIGINAL = "original"
IDENTITY = "identity"

_PLACEHOLDER_RE = re.compile(r"(?<!\w)X(?!\w)")
_DETOK = [
    (re.compile(r" ([,.;:!?%)\]])"), r"\1"),                       # "over ." -> "over."
    (re.compile(r"([(\[]) "), r"\1"),                              # "( x" -> "(x"
    (re.compile(r"(\w) ('(?:s|re|t|ll|ve|m|d)|n't)\b(?!')", re.I), r"\1\2"),  # "It 's"
    (re.compile(r"(\w) ' (s|re|t|ll|ve|m|d)\b", re.I), r"\1'\2"),  # "doesn ' t"
]
_LINE_BREAK = re.compile(r"\s*[\r\n]+\s*")


def version_name(translator: str, pivot: str) -> str:
    return f"rt:{translator}:{pivot}"


def parse_version(name: str) -> tuple[str, str] | None:
    if not name.startswith("rt:"):
        return None
    _, translator, pivot = name.split(":")
    return translator, pivot


def detokenize(text: str) -> str:
    text = _LINE_BREAK.sub(" ", text)
    for pat, rep in _DETOK:
        text = pat.sub(rep, text)
    return text


def placeholder_offsets(text: str) -> list[int]:
    return [m.start() for m in _PLACEHOLDER_RE.finditer(text)]


def round_trip_sentences(source: pd.DataFrame, translations: pd.DataFrame) -> pd.DataFrame:
    """The source sentence table with `text` replaced by the detokenized back-translation
    (`translations` has the keys and a `back` column)."""
    keys = ["run_id", "turn_idx", "sentence_id"]
    out = source.merge(translations[keys + ["back"]], on=keys, how="left",
                       validate="one_to_one")
    if out["back"].isna().any():
        raise RuntimeError(f"{int(out['back'].isna().sum())} sentences have no translation")
    text = out["back"].map(detokenize)
    n_src = out["placeholders"].map(lambda p: len(p) if p is not None else 0)
    back = [placeholder_offsets(t) if n else [] for t, n in zip(text, n_src)]
    return out.assign(text=text, placeholders=back).drop(columns="back")
