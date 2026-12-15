"""Dependency-parse the turn-final reply prose.

The input is *prose sentences*, not raw markdown: `text.tokenize.analyze_document`
already returns the prose segmentation (dropped markup, hard boundaries), and each `SentenceText` it carries is the
verbatim prose slice its `Sentence` was tokenized from — code spans, paths and math
already dropped, punctuation still in place. Parsing that string rather than the raw
reply is what keeps `parses.parquet` joinable to `tokens.parquet` on
`(run_id, turn_idx, sentence_id)`, and keeps the parser from seeing a code block.

Two consequences of parsing the segmentation rather than re-segmenting:

* **Inline code is a word, other dropped spans end a sentence.** "the `foo` parameter is
  set" is parsed as "the X parameter is set": the placeholder X keeps the sentence whole.
  Spans that are dropped outright (URLs, paths, math) still end the segment, which is the
  boundary rule doing its job, not a parse failure.
* **spaCy may disagree with syntok.** Where it does, the doc has more than one root; we
  keep spaCy's trees as-is and record `spacy_sent_idx`, so nothing is silently merged.

`docs_from_parses()` is the inverse: it rebuilds real spaCy `Doc`s (with heads, deps,
POS and lemmas) from the parquet, so downstream matchers (the `detectors`) run
off the stored parse instead of re-parsing. Same trees, no second parser run, no drift.

**Label scheme.** spaCy's English pipelines emit ClearNLP/OntoNotes dependency labels
(`neg`, `acomp`, `pobj`, `ROOT`), *not* Universal Dependencies, even though `upos` is
genuine UD. Every model-vs-model and model-vs-baseline contrast runs the same parser
on both sides, so the scheme is a constant; only a comparison against a UD gold
treebank would be affected, and it would have to handle the mismatch explicitly.
"""
from __future__ import annotations

from collections.abc import Iterable, Iterator

import pandas as pd

from .text.tokenize import SentenceText, analyze_document

# The choice is a measurement, not a preference: parse with `en_core_web_lg` unless
# the two models disagree on more than 8% of arcs, in which case trf is required and
# the extra CPU time is acceptable. The two disagreed on **19.4% of arcs (LAS)** over
# 500 sentences of the paper's corpus, so trf is the pipeline parser and lg is the
# model it is checked against.
SPACY_MODEL = "en_core_web_trf"
ALT_MODEL = "en_core_web_lg"

# Segment kinds that are running prose. Headings and table cells are tokenized and
# parsed (so `parses.parquet` covers the whole corpus) but excluded from the syntax
# profiles by default: a heading is a noun phrase by convention, so leaving them in
# would read as a real POS difference between a model that uses headings and one that
# does not, which is a formatting fact, not a syntactic one.
PROSE_KINDS = ("paragraph", "list_item", "blockquote")

# A single parse unit longer than this is a runaway (an unsegmentable table row, a
# pathological list). Truncating protects the parser's memory without dropping the row.
MAX_SENT_CHARS = 20_000

# The per-token tail every parse table ends with. What comes *before* it is whatever
# keys the caller supplied — `(run_id, setting, …, turn_idx)` for replies,
# `(tier, doc_id)` for the human baselines — so one builder serves both.
PARSE_TAIL = [
    "sentence_id", "segment_id", "segment_kind", "spacy_sent_idx",
    "i", "text", "ws", "lemma", "upos", "tag", "dep", "head_i", "is_sent_root",
    "is_placeholder",
]


def load_nlp(model: str = SPACY_MODEL, exclude: Iterable[str] = ("ner",)):
    """The parsing pipeline. NER is excluded: no measure reads entities."""
    import spacy

    nlp = spacy.load(model, exclude=list(exclude))
    nlp.max_length = max(nlp.max_length, MAX_SENT_CHARS * 2)
    # The inline-code placeholder must stay one token: spaCy otherwise reads
    # "X." as an initial and "X/" as one word, swallowing the sentence-final period.
    from spacy.symbols import ORTH

    from .text.prose import PLACEHOLDER
    for punct in (".", "/", ",", ":", ";", ")"):
        nlp.tokenizer.add_special_case(PLACEHOLDER + punct,
                                       [{ORTH: PLACEHOLDER}, {ORTH: punct}])
    return nlp


# --------------------------------------------------------------------------------------
# Sentence sourcing
# --------------------------------------------------------------------------------------

def iter_document_sentences(
    md_text: str, keys: dict
) -> Iterator[tuple[dict, SentenceText]]:
    """One markdown document -> (keys, SentenceText) pairs, prose only.

    The same call `extract.py` makes, so `sentence_id` here is the `sentence_id` in
    `tokens.parquet` for the same reply.
    """
    for st in analyze_document(md_text).sentence_texts:
        yield keys, st


def iter_reply_sentences(replies: pd.DataFrame) -> Iterator[tuple[dict, SentenceText]]:
    for reply in replies.itertuples(index=False):
        keys = {
            "run_id": reply.run_id,
            "setting": reply.setting,
            "model_key": reply.model_key,
            "seed_id": reply.seed_id,
            "turn_idx": int(reply.turn_idx),
        }
        yield from iter_document_sentences(reply.text_raw, keys)


# --------------------------------------------------------------------------------------
# Parsing
# --------------------------------------------------------------------------------------

def parse_sentences(
    nlp,
    pairs: Iterable[tuple[dict, SentenceText]],
    batch_size: int = 128,
    n_process: int = 1,
):
    """(keys, SentenceText) -> (keys, SentenceText, Doc), one Doc per prose sentence.

    Each sentence is its own Doc because the segmentation is already fixed upstream;
    token indices and `head_i` are therefore sentence-local, which is what makes the
    parquet self-describing (a row's head is findable without the rest of the reply).
    """
    pairs = ((k, st) for k, st in pairs if st.text.strip())
    texts = ((st.text[:MAX_SENT_CHARS], (k, st)) for k, st in pairs)
    for doc, (keys, st) in nlp.pipe(
        texts, as_tuples=True, batch_size=batch_size, n_process=n_process
    ):
        yield keys, st, doc


def doc_rows(keys: dict, st: SentenceText, doc) -> list[dict]:
    placeholders = set(st.placeholders)
    sent_idx = {}
    for k, sent in enumerate(doc.sents):
        for tok in sent:
            sent_idx[tok.i] = k
    return [
        {
            **keys,
            "sentence_id": st.sentence_id,
            "segment_id": st.segment_id,
            "segment_kind": st.segment_kind,
            "spacy_sent_idx": sent_idx.get(tok.i, 0),
            "i": tok.i,
            "text": tok.text,
            "ws": tok.whitespace_ != "",
            "lemma": tok.lemma_,
            "upos": tok.pos_,
            "tag": tok.tag_,
            "dep": tok.dep_,
            "head_i": tok.head.i,
            "is_sent_root": tok.head.i == tok.i,
            # The word standing in for a dropped inline code span.
            "is_placeholder": tok.idx in placeholders,
        }
        for tok in doc
    ]


def build_parses(
    pairs: Iterable[tuple[dict, SentenceText]],
    nlp=None,
    n_process: int = 1,
    batch_size: int = 128,
) -> pd.DataFrame:
    nlp = nlp if nlp is not None else load_nlp()
    rows: list[dict] = []
    for keys, st, doc in parse_sentences(nlp, pairs, batch_size, n_process):
        rows.extend(doc_rows(keys, st, doc))
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    return df[[c for c in df.columns if c not in PARSE_TAIL] + PARSE_TAIL]


# --------------------------------------------------------------------------------------
# Parquet -> Doc (matchers run off the stored parse, not a second parser run)
# --------------------------------------------------------------------------------------

def doc_from_rows(vocab, rows: pd.DataFrame):
    """Rebuild one sentence's spaCy `Doc` from its `parses.parquet` rows.

    `heads`/`deps` are passed to the constructor, which is what makes
    `doc.has_annotation("DEP")` true and lets `DependencyMatcher` run on it.

    Heads are remapped through the surviving `i` values rather than used directly:
    callers routinely hand this function a *filtered* slice (SPACE tokens dropped, or
    only the prose segment kinds), and then stored index `k` is no longer row `k`. A
    token whose head was filtered away becomes its own head — a local root — which is
    the only honest reading once its governor is gone.
    """
    from spacy.tokens import Doc

    rows = rows.sort_values("i")
    at = {int(v): r for r, v in enumerate(rows["i"].tolist())}
    heads = [at.get(int(h), r) for r, h in enumerate(rows["head_i"].tolist())]
    deps = [d if heads[r] != r else "ROOT" for r, d in enumerate(rows["dep"].tolist())]
    return Doc(
        vocab,
        words=rows["text"].tolist(),
        spaces=rows["ws"].astype(bool).tolist(),
        pos=rows["upos"].tolist(),
        tags=rows["tag"].tolist(),
        lemmas=rows["lemma"].tolist(),
        heads=heads,
        deps=deps,
    )


def docs_from_parses(vocab, parses: pd.DataFrame, keys: tuple[str, ...]):
    """Yield (key_tuple, sentence rows-frame, Doc) in document order."""
    order = list(keys) + ["sentence_id"]
    for group_key, group in parses.sort_values(order + ["i"]).groupby(
        order, sort=False
    ):
        yield tuple(group_key[: len(keys)]), group_key[-1], doc_from_rows(vocab, group)
