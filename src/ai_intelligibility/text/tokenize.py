"""Boundary-aware word tokenization.

`tokenize_document(md_text)` is the shared tokenizer: `build-reference` runs *this
function* over the reference corpora (Wikipedia, Stack Exchange, OpenSubtitles, or your
own). That identity is not a convenience, it is what makes the comparison valid — a precompiled n-gram table cannot
be re-tokenized, so split `load bearing` can only be counted in a reference that was
split the same way. Any change here changes the reference corpora too.

The three rules that carry the study:

* **Hyphens split into bigram pairs** (`load-bearing` -> `load`, `bearing`) with
  `is_hyphenated` provenance kept, because orthographic hyphenation may itself *reduce*
  processing cost and is therefore a factor to test, not noise to erase. Guarded against
  line-break hyphens (handled upstream in `prose.py`), en-dash numeric ranges, negative
  numbers, and bound-morpheme prefixes.
* **Slashes split only after code/paths/URLs are gone** (`prose.py` guarantees the
  ordering) and only between two alphabetic parts of length >= 2.
* **No n-gram crosses a boundary.** `boundary_before` is set on the first token of every
  segment (a hard boundary: block end, list item, table cell, dropped span) and of
  every sentence.

Lowercased match form for counting; surface form and character offsets into the original
markdown retained so any candidate can be shown in context. No lemmatization —
the frequency of the inflected form is what a reader encounters.
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from syntok import segmenter as _syntok

from .prose import PATH_SEGMENTS, ProseDoc, Segment, parse_markdown

__all__ = [
    "Token",
    "Sentence",
    "SentenceText",
    "DocTokens",
    "tokenize_document",
    "analyze_document",
    "iter_ngrams",
    "SENTENCE_SEGMENTER",
    "PREFIX_STOPLIST",
]

# Recorded with the extraction outputs. syntok is chosen over pysbd on throughput
# (measured 269k vs 52k words/s on the paper's corpus, at indistinguishable quality on
# `et al.` / `e.g.` / `U.S.` / decimals) because the reference tables run this same
# function over gigatoken corpora.
SENTENCE_SEGMENTER = "syntok"

# Bound morphemes whose "bigram" is not a word combination at all. The first eight are
# the core list; the rest are the same closed class. Free words that merely *look* like
# prefixes (`over`, `under`, `self`, `mid`, `well`) are deliberately absent — splitting
# `over-engineered` into a real bigram is correct.
PREFIX_STOPLIST = frozenset({
    "re", "non", "pre", "post", "anti", "sub", "co", "multi",
    "un", "de", "dis", "inter", "intra", "semi", "pseudo", "quasi", "micro", "macro",
    "mono", "poly", "hyper", "hypo", "trans", "uni", "omni", "proto", "neo", "ultra",
    "bi", "tri", "auto", "meta", "ex", "counter", "hemi", "infra", "supra",
    # `no` is here because `no-op` is a prefix hyphen to guard. It is a
    # free word, unlike the rest of the list, so this also blocks `no-go`/`no-nonsense`
    # — all three are lexicalized compounds, so the cost of keeping them whole is small.
    "no",
})

_PATH_SEGMENT_SET = frozenset(
    p.replace("\\", "") for p in PATH_SEGMENTS.split("|")
)

_ALNUM = r"[^\W_]"
# Joiners that may sit *inside* a token. `_` is absent: snake_case is dropped as a
# residual identifier in prose.py, where a boundary can still be inserted for it.
_JOIN = r"[-‐‑‒–—/.,'’]"
_CHUNK_RE = re.compile(rf"{_ALNUM}+(?:{_JOIN}+{_ALNUM}+)*")
_PART_RE = re.compile(rf"{_ALNUM}+")
_DIGIT_RUN = re.compile(r"\d+(?:[.,]\d+)*")
_SENT_END_RE = re.compile(r"[.!?…](?:[\s\"'’)\]]|$)")

_HYPHENS = "-‐‑‒"
_DASHES = "–—"


@dataclass(frozen=True, slots=True)
class Token:
    token: str            # lowercased match form, digits normalized to <NUM>
    surface: str          # verbatim source form
    char_start: int       # offsets into the *original markdown*, not the prose
    char_end: int
    is_hyphenated: bool
    is_slash: bool
    is_num: bool
    boundary_before: bool
    hyphen_disposition: str   # "" | "split" | "prefix" | "guarded" | "dash"


@dataclass(frozen=True, slots=True)
class Sentence:
    sentence_id: int
    segment_id: int
    segment_kind: str
    tokens: list[Token]


@dataclass(frozen=True, slots=True)
class SentenceText:
    """The verbatim prose slice that a `Sentence` was tokenized from.

    The dependency parse reads prose, and a parser needs exactly what the word tokenizer throws
    away: the em dash that sets off an appositive, the `?` that makes a question, the
    `:` after "here's the thing". So the same segmentation is exposed twice — as
    boundary-aware tokens (`Sentence`) and as the raw string — built in one pass so the
    two cannot drift, with `sentence_id` as the join key. The string is the *prose*, so
    every dropped span (code spans, paths, math) is already gone from it.
    """

    sentence_id: int
    segment_id: int
    segment_kind: str
    text: str
    char_start: int   # into the original markdown
    char_end: int
    placeholders: tuple[int, ...] = ()   # offsets into `text` of PLACEHOLDER words


@dataclass(slots=True)
class DocTokens:
    sentences: list[Sentence]
    census: Counter
    n_unaligned: int
    n_prose_chars: int
    sentence_texts: list[SentenceText] = field(default_factory=list)


def _match_form(surface: str) -> str:
    s = surface.lower().replace("’", "'")
    if any(ch.isdigit() for ch in s):
        s = _DIGIT_RUN.sub("<NUM>", s)
    return s


def _cut_for(join: str, left: str, right: str) -> str:
    """How the joiner between two alnum parts should be treated."""
    if "/" in join:
        # Slash rule: both sides alphabetic, length >= 2, neither a known path segment.
        if (
            left.isalpha() and right.isalpha()
            and len(left) >= 2 and len(right) >= 2
            and left.lower() not in _PATH_SEGMENT_SET
            and right.lower() not in _PATH_SEGMENT_SET
        ):
            return "slash"
        return "none"
    if any(c in _DASHES for c in join):
        # An en dash is a range or an aside, never a compound: `40–79` must not become a
        # hyphen bigram. Separate tokens, no hyphenation provenance.
        return "dash"
    if any(c in _HYPHENS for c in join):
        if left.lower() in PREFIX_STOPLIST:
            return "prefix"
        if not (left.isalpha() or right.isalpha()):
            # `15-20`: a numeric range, not a compound. Kept whole -> `<NUM>-<NUM>`.
            return "guarded"
        return "hyphen"
    # Apostrophes, decimal points and thousands separators never split.
    return "none"


def _chunk_tokens(chunk: str) -> list[tuple[int, int, bool, bool, str]]:
    """Split one chunk into (start, end, is_hyphenated, is_slash, disposition) groups."""
    parts = [(m.group(), m.start(), m.end()) for m in _PART_RE.finditer(chunk)]
    if len(parts) == 1:
        return [(parts[0][1], parts[0][2], False, False, "")]

    cuts = [
        _cut_for(chunk[parts[i][2]:parts[i + 1][1]], parts[i][0], parts[i + 1][0])
        for i in range(len(parts) - 1)
    ]

    out: list[tuple[int, int, bool, bool, str]] = []
    group_start_i = 0
    for i in range(len(parts)):
        is_last = i == len(parts) - 1
        cut_after = "" if is_last else cuts[i]
        if cut_after in ("", "none", "prefix", "guarded") and not is_last:
            continue
        cut_before = cuts[group_start_i - 1] if group_start_i > 0 else ""
        start = parts[group_start_i][1]
        end = parts[i][2]
        # A group's provenance comes from the cuts on *either* side of it: both halves of
        # `load-bearing` are hyphenated, both halves of `and/or` are slashed.
        touching = {cut_before, cut_after} - {""}
        is_hyph = "hyphen" in touching
        is_slash = "slash" in touching
        if is_hyph:
            disposition = "split"
        elif "dash" in touching:
            disposition = "dash"
        elif "prefix" in cuts[group_start_i:i]:
            disposition = "prefix"
        elif "guarded" in cuts[group_start_i:i]:
            disposition = "guarded"
        else:
            disposition = ""
        out.append((start, end, is_hyph, is_slash, disposition))
        group_start_i = i + 1
    return out


def _sentence_spans(text: str) -> list[tuple[int, int]]:
    """Sentence spans covering all of `text` (fast path when there is nothing to split)."""
    if not _SENT_END_RE.search(text):
        return [(0, len(text))]
    starts: list[int] = []
    for paragraph in _syntok.process(text):
        for sentence in paragraph:
            toks = [t for t in sentence if t.value]
            if toks:
                starts.append(toks[0].offset)
    if not starts:
        return [(0, len(text))]
    starts[0] = 0
    return [
        (starts[i], starts[i + 1] if i + 1 < len(starts) else len(text))
        for i in range(len(starts))
    ]


def _tokenize_span(
    segment: Segment, start: int, end: int, census: Counter, first_in_segment: bool
) -> list[Token]:
    tokens: list[Token] = []
    text = segment.text
    boundary_pending = True   # sentence start is always a boundary
    skip = set(segment.placeholders)
    for m in _CHUNK_RE.finditer(text, start, end):
        if m.start() in skip:
            # A dropped span's stand-in word: not a token, and no n-gram spans it.
            boundary_pending = True
            continue
        chunk = m.group()
        base = m.start()
        for c_start, c_end, is_hyph, is_slash, disposition in _chunk_tokens(chunk):
            surface = chunk[c_start:c_end]
            form = _match_form(surface)
            src_start, src_end = segment.src_span(base + c_start, base + c_end)
            tokens.append(Token(
                token=form,
                surface=surface,
                char_start=src_start,
                char_end=src_end,
                is_hyphenated=is_hyph,
                is_slash=is_slash,
                is_num="<NUM>" in form,
                boundary_before=boundary_pending,
                hyphen_disposition=disposition,
            ))
            boundary_pending = False
            if is_hyph:
                census["hyphen_split_token"] += 1
            if is_slash:
                census["slash_split_token"] += 1
            if disposition == "prefix":
                census["hyphen_prefix_kept"] += 1
            if disposition == "guarded":
                census["hyphen_guarded"] += 1
            if "<NUM>" in form:
                census["digits"] += 1
    if tokens and first_in_segment:
        census["segment_boundary"] += 1
    return tokens


def analyze_document(md_text: str, doc: ProseDoc | None = None) -> DocTokens:
    """Full pipeline over one markdown document, with the markup census."""
    doc = doc if doc is not None else parse_markdown(md_text)
    census = Counter(doc.census)
    sentences: list[Sentence] = []
    texts: list[SentenceText] = []
    n_prose_chars = 0
    sid = 0
    for segment_id, segment in enumerate(doc.segments):
        n_prose_chars += len(segment.text)
        for k, (start, end) in enumerate(_sentence_spans(segment.text)):
            toks = _tokenize_span(segment, start, end, census, first_in_segment=(k == 0))
            if not toks:
                continue
            sentences.append(Sentence(sid, segment_id, segment.kind, toks))
            src_start, src_end = segment.src_span(start, end)
            texts.append(SentenceText(
                sid, segment_id, segment.kind, segment.text[start:end], src_start, src_end,
                tuple(p - start for p in segment.placeholders if start <= p < end),
            ))
            sid += 1
    census["sentence"] = len(sentences)
    census["token"] = sum(len(s.tokens) for s in sentences)
    return DocTokens(sentences, census, doc.n_unaligned, n_prose_chars, texts)


def tokenize_document(md_text: str) -> list[Sentence]:
    """Markdown -> sentences of boundary-aware tokens. The reference-table entry point."""
    return analyze_document(md_text).sentences


def iter_ngrams(sentences: list[Sentence], n: int = 2):
    """Yield n-grams as Token tuples, never crossing a boundary.

    This is the executable form of the boundary rule: scoring code should build its
    candidates through here rather than re-deriving "which adjacent tokens may pair",
    which is exactly the step that manufactures *the parameter* out of
    "the `ess_threshold` parameter".
    """
    for sentence in sentences:
        run: list[Token] = []
        for tok in sentence.tokens:
            if tok.boundary_before:
                run = []
            run.append(tok)
            if len(run) >= n:
                yield tuple(run[-n:])
