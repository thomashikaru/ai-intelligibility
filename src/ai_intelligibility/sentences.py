"""Documents -> the sentence table every later stage reads.

A document's text is read as Markdown (plain text is valid Markdown: paragraphs are
separated by blank lines). The prose extractor (`text.prose`) drops fenced code, HTML
and images; replaces inline code, URLs, file paths, identifiers and inline math with the
one-word placeholder `X`; and makes headings, list items, table cells and paragraph
breaks hard boundaries that no sentence or n-gram crosses. Sentences are split with
syntok.

Each row of the sentence table is one sentence of one document:

    run_id, turn_idx   the internal unit key: run_id = doc_id, turn_idx = 0
    sentence_id        0, 1, 2, ... within the document
    segment_id         the Markdown block the sentence came from
    segment_kind       paragraph | list_item | blockquote | heading | table_cell | ...
    text               the sentence's prose, placeholders in place
    placeholders       offsets into `text` of the placeholder words
    standins           masked words (e.g. stand-in names) inside the sentence

Two optional per-document inputs reproduce the paper's essay handling:

* `headings`: lines of the text that are section headings written as plain
  paragraphs; their sentences are relabelled `heading` (left out of the prose
  measures, as Markdown headings are).
* `mask_spans`: character ranges of the text to treat as masked words (the essay
  corpus replaces student names with stand-ins). N-gram windows touching them are left
  out, and their tokens leave the part-of-speech profile.
"""
from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterable, Iterator

import pandas as pd

from .text.prose import parse_markdown
from .text.tokenize import SentenceText, analyze_document

SENT_KEYS = ["run_id", "turn_idx", "sentence_id"]
UNIT_KEYS = ["run_id", "turn_idx"]


def _as_list(v) -> list:
    if v is None:
        return []
    if isinstance(v, str):
        v = v.strip()
        return json.loads(v) if v else []
    try:
        return list(v)
    except TypeError:
        return []


def heading_ranges(text: str, headings: list[str]) -> list[tuple[int, int]]:
    """Character ranges of the paragraphs that are listed headings."""
    wanted = list(headings)
    out: list[tuple[int, int]] = []
    pos = 0
    for para in text.split("\n\n"):
        if para in wanted:
            out.append((pos, pos + len(para)))
            wanted.remove(para)
        pos += len(para) + 2
    if wanted:
        raise ValueError(f"headings not found as whole paragraphs: {wanted}")
    return out


def _inside(start: int, end: int, ranges: list[tuple[int, int]]) -> bool:
    return any(a <= start and end <= b for a, b in ranges)


def document_sentences(doc_id: str, text: str, headings=None, mask_spans=None
                       ) -> Iterator[dict]:
    """The sentence rows of one document."""
    heads = heading_ranges(text, _as_list(headings)) if headings is not None and \
        len(_as_list(headings)) else []
    spans = [tuple(s) for s in _as_list(mask_spans)]
    doc = parse_markdown(text)
    analyzed = analyze_document(text, doc)
    for st in analyzed.sentence_texts:
        if heads and _inside(st.char_start, st.char_end, heads):
            st = dataclasses.replace(st, segment_kind="heading")
        standins = sorted({text[a:b] for a, b in spans
                           if a < st.char_end and b > st.char_start})
        yield {"run_id": doc_id, "turn_idx": 0, "sentence_id": st.sentence_id,
               "segment_id": st.segment_id, "segment_kind": st.segment_kind,
               "text": st.text, "placeholders": list(st.placeholders),
               "standins": standins}


SENTENCE_COLUMNS = ["run_id", "turn_idx", "sentence_id", "segment_id", "segment_kind",
                    "text", "placeholders", "standins"]


def build_sentences(docs: Iterable) -> pd.DataFrame:
    """`Document`s -> the sentence table (empty sentences dropped)."""
    rows: list[dict] = []
    for d in docs:
        rows.extend(document_sentences(d.doc_id, d.text, d.headings, d.mask_spans))
    df = pd.DataFrame(rows, columns=SENTENCE_COLUMNS)
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    return df


def sentence_text(row) -> SentenceText:
    """A sentence-table row as the parser's input record."""
    return SentenceText(int(row.sentence_id), int(row.segment_id), row.segment_kind,
                        row.text, 0, len(row.text),
                        tuple(int(p) for p in (row.placeholders if row.placeholders is not None
                                               else ())))
