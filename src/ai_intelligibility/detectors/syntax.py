"""Per-turn POS / dependency profiles and within-run drift.

One row per analysis unit — `(run_id, turn_idx)` for the replies, `(tier, doc_id)` for
the human baselines — carrying:

* the **POS profile**: proportions over the 17 UPOS tags;
* the **deprel profile**: proportions over the parser's 45 dependency labels;
* **summary scalars**: mean dependency length, tree depth, sentence length, clauses per
  sentence, noun/verb ratio, pre-modification density;
* **drift**: Jensen–Shannon divergence of this unit's profiles from the run's opening
  turns and from the model x setting grand profile.

Four measurement choices worth stating, because each one could otherwise be read as a
style difference when it is a bookkeeping difference:

* **`SPACE` tokens are dropped everywhere.** spaCy emits it, UD does not; it is a
  whitespace artifact and would put a formatting habit into the denominator of all 17
  proportions.
* **`PUNCT` is kept.** It *is* one of the 17 UPOS tags, and em-dash habits are part of
  the question this study asks. `punct_rate` is broken out so any downstream model can
  condition on it.
* **Dependency length excludes punctuation on both ends** (the dependency-length
  minimization literature's convention): an em dash attached to a clause root is not a
  syntactic dependency anyone processes, and models differ enough in punctuation to
  move the mean on their own.
* **Distributions are pooled from counts, never averaged over proportions.** A 6-token
  turn and a 600-token turn contribute in proportion to their evidence.

Everything here is descriptive; inference happens downstream (`stats`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..parse import PROSE_KINDS

# The 17 Universal POS tags. spaCy's `SPACE` is not among them and is dropped upstream.
UPOS_TAGS = (
    "ADJ", "ADP", "ADV", "AUX", "CCONJ", "DET", "INTJ", "NOUN", "NUM", "PART",
    "PRON", "PROPN", "PUNCT", "SCONJ", "SYM", "VERB", "X",
)

# `spacy.load("en_core_web_trf").get_pipe("parser").labels` for spaCy 3.8 English —
# ClearNLP/OntoNotes labels, *not* Universal Dependencies (see `parse`).
# Hard-coded rather than read from the model so that a tier which happens to contain no
# `csubjpass` gets a zero column instead of a missing one; the constant must still match
# the installed model's labels.
DEPRELS = (
    "ROOT", "acl", "acomp", "advcl", "advmod", "agent", "amod", "appos", "attr", "aux",
    "auxpass", "case", "cc", "ccomp", "compound", "conj", "csubj", "csubjpass", "dative",
    "dep", "det", "dobj", "expl", "intj", "mark", "meta", "neg", "nmod", "npadvmod",
    "nsubj", "nsubjpass", "nummod", "oprd", "parataxis", "pcomp", "pobj", "poss",
    "preconj", "predet", "prep", "prt", "punct", "quantmod", "relcl", "xcomp",
)

# The clause set. `relcl` is spaCy's spelling of UD `acl:relcl`; `acl` covers the
# remaining non-relative clausal modifiers.
CLAUSE_DEPS = ("advcl", "ccomp", "xcomp", "acl", "relcl")

POS_COLS = tuple(f"pos_{t}" for t in UPOS_TAGS)
DEP_COLS = tuple(f"dep_{d}" for d in DEPRELS)

REPLY_KEYS = ("run_id", "turn_idx")
MAX_DEPTH_ITERS = 128


# --------------------------------------------------------------------------------------
# Token-level derivations
# --------------------------------------------------------------------------------------

def prepare(parses: pd.DataFrame, prose_only: bool = True) -> pd.DataFrame:
    """Sort, filter and attach the row-level quantities the aggregates need.

    Adds `_row` (global position), `_head_row` (the head's global position), `depth`
    (arcs from the root of its spaCy sentence) and `dep_len`. Head indices in the
    parquet are sentence-local, so translating them once here is what lets every
    downstream statistic be a vectorized groupby rather than a per-sentence loop.
    """
    df = parses[parses["upos"] != "SPACE"]
    if prose_only:
        df = df[df["segment_kind"].isin(PROSE_KINDS)]
    if not len(df):
        return df.assign(_row=[], _head_row=[], depth=[], dep_len=[], _sent_uid=[])

    sort_cols = [c for c in ("tier", "doc_id", "run_id", "turn_idx") if c in df.columns]
    df = df.sort_values(sort_cols + ["sentence_id", "i"]).reset_index(drop=True)

    # A parse unit is one *sentence*; `i`/`head_i` are indices within it, so they have to
    # be translated to positions in this frame. It is done by lookup rather than by an
    # offset, because dropping the SPACE rows renumbers the frame *unevenly*: every row
    # after a removed token shifts by one more than the rows before it, so `row - i` is
    # not constant within a sentence and an offset would silently point at a neighbour.
    sent_uid = (
        df.groupby(sort_cols + ["sentence_id"], sort=False).ngroup()
        if sort_cols else df.groupby(["sentence_id"], sort=False).ngroup()
    ).to_numpy(dtype=np.int64)
    row = np.arange(len(df), dtype=np.int64)
    stride = np.int64(1) << 20   # > MAX_SENT_CHARS, so (sent_uid, i) packs losslessly
    at = pd.Series(row, index=sent_uid * stride + df["i"].to_numpy(dtype=np.int64))
    head_row = at.reindex(
        sent_uid * stride + df["head_i"].to_numpy(dtype=np.int64)
    ).to_numpy(dtype=float)
    # A head that was itself a SPACE token no longer exists; the dependent becomes a
    # local root rather than being attached to a stranger's row.
    head_row = np.where(np.isnan(head_row), row, np.nan_to_num(head_row)).astype(np.int64)

    is_root = head_row == row
    depth = np.zeros(len(df), dtype=np.int32)
    for _ in range(MAX_DEPTH_ITERS):
        nxt = np.where(is_root, 0, depth[head_row] + 1)
        if np.array_equal(nxt, depth):
            break
        depth = nxt

    df = df.assign(
        _row=row,
        _head_row=head_row,
        _sent_uid=sent_uid,
        _is_root=is_root,
        depth=depth,
        dep_len=np.abs(row - head_row),
    )
    return df


# --------------------------------------------------------------------------------------
# Profiles and scalars
# --------------------------------------------------------------------------------------

def _counts(df: pd.DataFrame, keys: list[str], col: str, vocab: tuple[str, ...],
            prefix: str) -> pd.DataFrame:
    counts = (
        pd.crosstab([df[k] for k in keys], df[col])
        .reindex(columns=list(vocab), fill_value=0)
    )
    counts.columns = [f"{prefix}{c}" for c in vocab]
    counts.index.names = keys
    return counts


def profile_counts(df: pd.DataFrame, keys: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Raw POS and deprel counts per unit (the quantity every pooled reference uses)."""
    return (
        _counts(df, keys, "upos", UPOS_TAGS, "pos_"),
        _counts(df, keys, "dep", DEPRELS, "dep_"),
    )


def scalars(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """The summary scalars, one row per unit."""
    is_punct = (df["upos"] == "PUNCT").to_numpy()
    # Arc length over content arcs only: both ends non-punctuation, and not the root's
    # self-loop.
    head_is_punct = is_punct[df["_head_row"].to_numpy()]
    arc_ok = ~df["_is_root"].to_numpy() & ~is_punct & ~head_is_punct

    # A placeholder for a dropped inline code span keeps its arcs but is not a
    # word of prose, so it stays out of the token counts.
    is_word = (~df["is_placeholder"].to_numpy(dtype=bool) if "is_placeholder" in df
               else np.ones(len(df), dtype=bool))
    work = df.assign(
        _word=is_word,
        _arc_len=np.where(arc_ok, df["dep_len"].to_numpy(), np.nan),
        _content=~is_punct & is_word,
        _clause=df["dep"].isin(CLAUSE_DEPS),
        _np_head=(df["upos"].isin(["NOUN", "PROPN"]) & (df["dep"] != "compound")),
        _premod=df["dep"].isin(["amod", "compound"]),
    )

    agg = work.groupby(keys, sort=False).agg(
        n_tokens=("_word", "sum"),
        n_content_tokens=("_content", "sum"),
        n_sentences=("_sent_uid", "nunique"),
        n_spacy_sentences=("_is_root", "sum"),
        mean_dep_len=("_arc_len", "mean"),
        max_dep_len=("_arc_len", "max"),
        mean_depth=("depth", "mean"),
        max_depth=("depth", "max"),
        n_clauses=("_clause", "sum"),
        n_np_heads=("_np_head", "sum"),
        n_premod=("_premod", "sum"),
    )

    # Tree depth is a property of a sentence, so the headline is the mean over sentences
    # of each sentence's maximum depth — not the mean over tokens, which a long flat NP
    # would drag down.
    per_sent = work.groupby(keys + ["_sent_uid"], sort=False).agg(
        _d=("depth", "max"), _len=("_content", "sum")
    )
    agg["mean_tree_depth"] = per_sent.groupby(keys, sort=False)["_d"].mean()
    agg["mean_sentence_length"] = per_sent.groupby(keys, sort=False)["_len"].mean()

    n_verb = work[work["upos"] == "VERB"].groupby(keys, sort=False).size()
    n_noun = work[work["upos"].isin(["NOUN", "PROPN"])].groupby(keys, sort=False).size()
    agg["n_verbs"] = n_verb.reindex(agg.index, fill_value=0)
    agg["n_nouns"] = n_noun.reindex(agg.index, fill_value=0)

    agg["clauses_per_sentence"] = agg["n_clauses"] / agg["n_spacy_sentences"]
    # AUX is deliberately not in the denominator: a copular style would otherwise look
    # verb-heavy for the same nominal content.
    agg["noun_verb_ratio"] = agg["n_nouns"] / agg["n_verbs"].replace(0, np.nan)
    agg["premod_per_np"] = agg["n_premod"] / agg["n_np_heads"].replace(0, np.nan)
    agg["punct_rate"] = 1 - agg["n_content_tokens"] / agg["n_tokens"]
    return agg


# Sentence-length bands for the length-standardized dependency length: upper edges in words (punctuation not counted). A sentence longer than the
# last edge is left out, because the coding replies have almost none: the smallest
# per-model count is 2 sentences at 26-30 words and 0 at 36-40.
LENGTH_BANDS = (5, 10, 15, 20, 30)


def band_labels(bands: tuple[int, ...] = LENGTH_BANDS) -> list[str]:
    lows = (1,) + tuple(b + 1 for b in bands[:-1])
    return [f"{lo}_{hi}" for lo, hi in zip(lows, bands)]


def arcs_by_sentence_length(parses: pd.DataFrame, keys: tuple[str, ...],
                            bands: tuple[int, ...] = LENGTH_BANDS) -> pd.DataFrame:
    """Per unit and sentence-length band: the summed arc length and the arc count.

    The same arcs as `mean_dep_len` (both ends non-punctuation, no root self-loop), with
    each arc placed in the band of its sentence's length in non-punctuation tokens.
    Columns `dl_arcsum_<lo>_<hi>` and `dl_arcs_<lo>_<hi>` per band; sentences longer than
    the last band are left out. A band-specific mean is `arcsum / arcs`, the analogue of
    an age-specific rate for direct standardization.
    """
    labels = band_labels(bands)
    cols = [f"dl_arcsum_{b}" for b in labels] + [f"dl_arcs_{b}" for b in labels]
    df = prepare(parses, prose_only=True)
    if not len(df):
        return pd.DataFrame(columns=list(keys) + cols)
    is_punct = (df["upos"] == "PUNCT").to_numpy()
    head_is_punct = is_punct[df["_head_row"].to_numpy()]
    arc_ok = ~df["_is_root"].to_numpy() & ~is_punct & ~head_is_punct
    sent_len = pd.Series(~is_punct).groupby(df["_sent_uid"].to_numpy()).transform("sum")
    band = np.searchsorted(np.asarray(bands), sent_len.to_numpy(), side="left")
    keep = arc_ok & (band < len(bands))
    arcs = df.loc[keep, list(keys)].assign(
        _band=np.asarray(labels)[band[keep]],
        _len=df.loc[keep, "dep_len"].to_numpy(dtype=float))
    agg = arcs.groupby(list(keys) + ["_band"])["_len"].agg(["sum", "size"]).unstack("_band")
    out = pd.DataFrame(index=agg.index)
    for b in labels:
        out[f"dl_arcsum_{b}"] = agg["sum"][b] if b in agg["sum"] else 0.0
        out[f"dl_arcs_{b}"] = agg["size"][b] if b in agg["size"] else 0
    out = out.fillna(0).reset_index()
    units = df[list(keys)].drop_duplicates()
    out = units.merge(out, on=list(keys), how="left").fillna(0)
    out[[f"dl_arcs_{b}" for b in labels]] = out[[f"dl_arcs_{b}" for b in labels]].astype(int)
    return out[list(keys) + cols]


def unit_metrics(parses: pd.DataFrame, keys: tuple[str, ...] = REPLY_KEYS,
                 prose_only: bool = True, carry: tuple[str, ...] = ()) -> pd.DataFrame:
    """Profiles + scalars per unit. `carry` names extra columns copied from the parse."""
    df = prepare(parses, prose_only=prose_only)
    keys = list(keys)
    if not len(df):
        return pd.DataFrame(columns=keys + list(POS_COLS) + list(DEP_COLS))

    pos_c, dep_c = profile_counts(df, keys)
    sc = scalars(df, keys)
    pos_p = pos_c.div(pos_c.sum(axis=1).replace(0, np.nan), axis=0)
    dep_p = dep_c.div(dep_c.sum(axis=1).replace(0, np.nan), axis=0)

    out = sc.join(pos_p).join(dep_p)
    if carry:
        first = df.groupby(keys, sort=False)[list(carry)].first()
        out = first.join(out)
    return out.reset_index()
