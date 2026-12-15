"""The measurement core: a sentence table -> parses -> per-sentence counts.

Everything is counted per sentence and summed over documents later, so that sentences
can be left out (the round trip's loop rule) without recomputing anything, and so that
every pooled value is a sum of numerators over a sum of denominators.

Which sentences the detectors look at follows the paper:

* the **denominators** of the parse-based rates (`n_parse_tokens`) and the dependency
  arcs count prose sentences only (paragraphs, list items, block quotes: not headings
  or table cells), with SPACE tokens dropped;
* the **detectors** (object relatives, noun stacks, judge candidates) scan every
  segment kind in chat and code text, and prose segments only in essays
  (`detector_segments`: "all" or "prose").
"""
from __future__ import annotations

import pandas as pd

from .parse import PARSE_TAIL, PROSE_KINDS, doc_rows, load_nlp, parse_sentences
from .sentences import SENT_KEYS, sentence_text

STANDIN_UPOS = "STANDIN"
REL_KEEP = {"obj_rel_full": "n_rel_obj_full", "obj_rel_contact": "n_rel_obj_contact"}


def build_parses(sents: pd.DataFrame, nlp=None, batch_size: int = 64,
                 n_process: int = 1, log=print) -> pd.DataFrame:
    """Parse every sentence of a sentence table; one row per token.

    `in_standin` marks a token whose text is one of the sentence's masked words."""
    nlp = nlp if nlp is not None else load_nlp()
    standins = {(s.run_id, s.sentence_id): {w for name in s.standins for w in str(name).split()}
                for s in sents.itertuples(index=False)
                if s.standins is not None and len(s.standins)}
    pairs = (({"run_id": s.run_id, "turn_idx": int(s.turn_idx)}, sentence_text(s))
             for s in sents.itertuples(index=False))
    rows = []
    n = 0
    for keys, st, doc in parse_sentences(nlp, pairs, batch_size=batch_size,
                                         n_process=n_process):
        names = standins.get((keys["run_id"], st.sentence_id), set())
        for row in doc_rows(keys, st, doc):
            row["in_standin"] = row["text"] in names
            rows.append(row)
        n += 1
        if n % 2000 == 0:
            log(f"  parsed {n:,} sentences")
    cols = ["run_id", "turn_idx"] + PARSE_TAIL + ["in_standin"]
    df = pd.DataFrame(rows, columns=cols)
    # The detectors carry these through; they are constants inside one run.
    df["setting"] = ""
    df["model_key"] = ""
    df["seed_id"] = ""
    return df


def for_syntax(parses: pd.DataFrame) -> pd.DataFrame:
    """Masked tokens keep their parse but leave the part-of-speech profile."""
    out = parses.copy()
    out.loc[out["in_standin"].astype(bool), "upos"] = STANDIN_UPOS
    return out


def detector_parses(parses: pd.DataFrame, detector_segments: str) -> pd.DataFrame:
    if detector_segments == "all":
        return parses
    if detector_segments == "prose":
        return parses[parses["segment_kind"].isin(PROSE_KINDS)]
    raise ValueError(f"detector_segments={detector_segments!r}: 'all' or 'prose'")


def sentence_frame(sents: pd.DataFrame) -> pd.DataFrame:
    """One row per sentence: the keys every per-sentence table is joined onto."""
    f = sents[SENT_KEYS + ["segment_kind"]].copy()
    f["n_sentences"] = 1
    return f


def parse_counts(sents: pd.DataFrame, parses: pd.DataFrame, detector_segments: str,
                 need: set[str]) -> pd.DataFrame:
    """Per-sentence counts of the parse-only features.

    `need` names the features to compute: dependency_length, object_relatives,
    noun_stacks."""
    import spacy

    from .detectors import marked_usage as MU
    from .detectors import relatives as RL
    from .detectors import syntax as SM

    S = SENT_KEYS
    f = sentence_frame(sents)
    syn = SM.unit_metrics(for_syntax(parses), tuple(S))
    f = f.merge(syn[S + ["n_tokens"]].rename(columns={"n_tokens": "n_parse_tokens"}),
                on=S, how="left")
    det = detector_parses(parses, detector_segments)
    if "object_relatives" in need:
        _hits, _per = RL.classify_relatives(det, spacy.blank("en").vocab, keys=UNIT_KEYS_)
        hits = pd.DataFrame([h.__dict__ for h in _hits],
                            columns=["bucket", "head_text", "verb_text", "verb_tag",
                                     "clause", "run_id", "turn_idx", "sentence_id"])
        for bucket, col in REL_KEEP.items():
            c = hits[hits["bucket"] == bucket].groupby(S).size().rename(col)
            f = f.join(c, on=S)
    if "noun_stacks" in need:
        stacks = MU.noun_stacks(det, tuple(UNIT_KEYS_))
        deep = stacks[~stacks["has_propn"] & (stacks["size"] >= 3)]
        f = f.join(deep.groupby(S).size().rename("n_stack_deep"), on=S)
    if "dependency_length" in need:
        bands = SM.arcs_by_sentence_length(parses, tuple(S))
        f = f.merge(bands, on=S, how="left")
    for c in f.columns:
        if c.startswith(("n_", "dl_")):
            f[c] = f[c].fillna(0)
            if not c.startswith("dl_arcsum"):
                f[c] = f[c].astype(int)
    return f


UNIT_KEYS_ = ("run_id", "turn_idx")
