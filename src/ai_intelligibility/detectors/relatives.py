"""Relative clauses from a dependency parse: object relatives with and without a
relativizer (the paper's object-relative measure), plus the other relative types the
classifier separates so that they stay out of the object counts.

The classifier works on spaCy `Doc`s rebuilt from the stored parse
(`parse.docs_from_parses`), so it never runs the parser a second time.
"""
from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

KEYS = ("run_id", "turn_idx")

# --------------------------------------------------------------------------------------
# Relative-clause taxonomy (dependency-based; spaCy OntoNotes labels, not UD)
# --------------------------------------------------------------------------------------

SUBJECT_DEPS = {"nsubj", "nsubjpass", "csubj", "agent", "csubjpass"}
OBJECT_DEPS = {"dobj", "pobj", "attr", "iobj", "dative", "oprd"}
ADJUNCT_DEPS = {"advmod", "npadvmod", "prep", "pcomp"}
WH_RELATIVIZERS = {
    "that", "who", "whom", "which", "whose", "where", "when", "why",
    "whoever", "whomever", "whichever",
}
PARTICIPLE_TAGS = {"VBN", "VBG"}

# Bucket -> master column stem. `obj_rel` is emitted as the contact/full sum so the
# headline outcome (`rel_obj_per_1k`) rides the total while the split stays visible.
REL_BUCKETS = (
    "subj_rel", "obj_rel_contact", "obj_rel_full", "adjunct_rel",
    "infini_subj_rel", "infini_obj_rel",
    "reduced_subj", "reduced_obj", "rel_ambig",
)
REL_COLUMNS = {
    "subj_rel": "n_rel_subj",
    "obj_rel_contact": "n_rel_obj_contact",
    "obj_rel_full": "n_rel_obj_full",
    "adjunct_rel": "n_rel_adjunct",
    "infini_subj_rel": "n_rel_infini_subj",
    "infini_obj_rel": "n_rel_infini_obj",
    "reduced_subj": "n_rel_reduced_subj",
    "reduced_obj": "n_rel_reduced_obj",
    "rel_ambig": "n_rel_ambig",
}


@dataclass
class RelHit:
    bucket: str
    head_text: str
    verb_text: str
    verb_tag: str
    clause: str
    run_id: str
    turn_idx: int
    sentence_id: int


def _classify_relcl(tok) -> str:
    """Classify one `relcl` token by the role of its gap.

    The gap role sits on the relativizer in this scheme (`that`/`who` carries
    `nsubj` for a subject relative, an object dep for an object relative; `ref` is
    unused). Contact relatives — overt subject, gapped object, no relativizer — are
    a reliable object-gap class and get their own bucket, because
    contact-vs-full is a register split (colloquial vs written) that pooling hides.
    """
    children = list(tok.children)
    wh = next((c for c in children if c.text.lower() in WH_RELATIVIZERS), None)
    if wh is not None:
        return _wh_role(wh)
    # A relativizer that is not a child of the clause verb still opens the clause: it
    # hangs off an embedded verb ("the projects [that] students have to complete"), is
    # stranded by a preposition ("the book [that] it is based on"), is a possessive
    # ("a student [whose] parent is sick") or follows a preposition ("a prism [through
    # which] …", "hundreds, [many of whom] …"). In essays, 10-30% of the clauses that would
    # otherwise be classed as contact relatives are these. The clause's left edge decides.
    lead = _leading_relativizer(tok)
    if lead is not None:
        return lead
    overt_subj = next(
        (c for c in children if c.dep_ in SUBJECT_DEPS
         and c.text.lower() not in WH_RELATIVIZERS and c is not tok.head),
        None,
    )
    overt_obj = next(
        (c for c in children if c.dep_ in OBJECT_DEPS
         and c.text.lower() not in WH_RELATIVIZERS),
        None,
    )
    if any(c.dep_ == "aux" and c.text.lower() == "to" for c in children):
        return "infini_rel"  # gap role resolved by _infini_gap_role
    if overt_subj is not None and overt_obj is None:
        return "obj_rel_contact"
    return "rel_ambig"


def _wh_role(wh) -> str:
    """The relative's bucket from the gap role its relativizer carries."""
    if wh.dep_ in SUBJECT_DEPS:
        return "subj_rel"
    if wh.dep_ in OBJECT_DEPS:
        return "obj_rel_full"
    if (wh.dep_ in ADJUNCT_DEPS or wh.dep_ in {"mark", "advmod"}
            or wh.text.lower() in {"where", "when", "why"}):
        return "adjunct_rel"
    return "rel_ambig"


def _leading_relativizer(tok) -> str | None:
    """Bucket for a `relcl` whose relativizer is in the clause but not a child of `tok`.

    Only the tokens before the clause verb that open the clause are looked at, so an
    inner complementizer ("talents they did not know [that] they had") never counts.
    """
    # Sorted: `subtree` is not in word order when an arc crosses ("a sport [that] I
    # was interested in" hangs "that" off "in", on the far side of "I was").
    before = sorted((t for t in tok.subtree if t.i < tok.i), key=lambda t: t.i)
    if not before:
        return None
    first = before[0]
    low = first.text.lower()
    if low == "whose":
        # The possessed noun carries the gap role ("whose parent is sick" -> subject).
        return _wh_role(first.head)
    if low in WH_RELATIVIZERS:
        return _wh_role(first)
    # Pied-piping: a preposition, or a quantifier + "of", before the relativizer.
    for t in before[1:3]:
        if t.text.lower() in WH_RELATIVIZERS - {"that"}:
            return "adjunct_rel" if first.pos_ == "ADP" else "rel_ambig"
    return None


def _infini_gap_role(tok) -> str:
    children = list(tok.children)
    overt_obj = any(c.dep_ in OBJECT_DEPS and c.text.lower() not in WH_RELATIVIZERS
                    for c in children)
    return "obj" if not overt_obj else "subj"


def _classify_acl(tok) -> str:
    """Reduced-relative bucket for a verbal `acl`, or 'skip'.

    Non-participial `acl` is complement/parse noise, not a reduced relative. A VBG
    participle that carries an overt subject of its own is not postmodifying its
    head noun — that is gerund-complement contamination — so
    it lands in `rel_ambig` rather than inflating `reduced_subj`.
    """
    if tok.tag_ not in PARTICIPLE_TAGS:
        return "skip"
    if tok.tag_ == "VBN":
        return "reduced_obj"
    if any(c.dep_ in SUBJECT_DEPS for c in tok.children):
        return "rel_ambig"
    return "reduced_subj"


def classify_relatives(parses_df: pd.DataFrame, vocab, keys=KEYS):
    """Classify every relcl/acl over reconstructed docs.

    Returns `(hits, per_turn)` where `per_turn` maps `(run_id, turn_idx)` to
    bucket->count with infinitivals split by gap role.
    """
    from ..parse import docs_from_parses

    per_turn: dict[tuple, dict[str, int]] = {}
    hits: list[RelHit] = []
    for kt, sid, doc in docs_from_parses(vocab, parses_df, keys):
        run_id = kt[0] if isinstance(kt, tuple) else kt
        turn_idx = kt[1] if isinstance(kt, tuple) else 0
        for tok in doc:
            bucket = None
            if tok.dep_ == "relcl":
                base = _classify_relcl(tok)
                bucket = (f"infini_{_infini_gap_role(tok)}_rel"
                          if base == "infini_rel" else base)
            elif tok.dep_ == "acl" and tok.pos_ in ("VERB", "AUX"):
                b = _classify_acl(tok)
                bucket = None if b == "skip" else b
            if bucket is None:
                continue
            key = (run_id, turn_idx)
            per_turn.setdefault(key, {})
            per_turn[key][bucket] = per_turn[key].get(bucket, 0) + 1
            hits.append(RelHit(bucket, tok.head.text, tok.text, tok.tag_,
                               " ".join(t.text for t in tok.subtree),
                               run_id, turn_idx, sid))
    return hits, per_turn
