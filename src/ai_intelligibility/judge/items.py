"""Candidate rows -> judge items: the sentence rebuilt from its parse, the target marked.

The sentence shown to a judge is rebuilt from the parse's tokens and their
whitespace flags, which reproduces the parsed string exactly. The target token is
wrapped in [brackets] in a second copy. Both are what the paper's judge received.
"""
from __future__ import annotations

import hashlib

import pandas as pd

from .base import CODE_SPAN_TEXT, FEATURE_PARTS, JudgeItem

KEYS = ["run_id", "turn_idx", "sentence_id"]


def rebuild_sentences(keys: pd.DataFrame, parses: pd.DataFrame) -> pd.DataFrame:
    """The token texts and spaces of each sentence named in `keys`, in order."""
    p = parses[KEYS + ["i", "text", "ws"]].merge(keys[KEYS].drop_duplicates(), on=KEYS)
    p = p.sort_values(KEYS + ["i"])
    p = p.assign(ws=p["ws"].map(lambda w: " " if w is True or w == " " else ""),
                 text=p["text"].fillna("").astype(str))
    rows = []
    for (run_id, turn_idx, sentence_id), g in p.groupby(KEYS, sort=False):
        rows.append({"run_id": run_id, "turn_idx": turn_idx, "sentence_id": sentence_id,
                     "tokens": list(g["text"]), "spaces": list(g["ws"])})
    return pd.DataFrame(rows, columns=KEYS + ["tokens", "spaces"])


def mark_target(items: pd.DataFrame) -> pd.DataFrame:
    """Add `sentence` and `sentence_marked` (the target token in [brackets])."""
    sentence, marked = [], []
    for r in items.itertuples():
        if r.tokens[r.i] != r.text:
            raise RuntimeError(
                f"token mismatch in {r.run_id} s{r.sentence_id} i{r.i}: "
                f"{r.tokens[r.i]!r} != {r.text!r}; the parses and candidates disagree")
        toks = list(r.tokens)
        sentence.append("".join(t + s for t, s in zip(toks, r.spaces)).strip())
        toks[r.i] = f"[{toks[r.i]}]"
        marked.append("".join(t + s for t, s in zip(toks, r.spaces)).strip())
    items = items.copy()
    items["sentence"] = sentence
    items["sentence_marked"] = marked
    return items.drop(columns=["tokens", "spaces"])


def item_ids(items: pd.DataFrame, part: str, version: str) -> pd.Series:
    """A stable id per item: the part, the text version and the token's full key."""
    out = pd.Series(
        [hashlib.sha256(f"{part}|{version}|{r.run_id}|{r.sentence_id}|{r.i}".encode())
         .hexdigest()[:16] for r in items.itertuples()], index=items.index)
    if not out.is_unique:
        raise RuntimeError("item ids are not unique: the candidate table has duplicates")
    return out


def build_items(cand: pd.DataFrame, parses: pd.DataFrame, feature: str,
                version: str) -> pd.DataFrame:
    """The item table for one feature and text version (one row per candidate)."""
    part = FEATURE_PARTS[feature][1]
    cols = KEYS + ["item_id", "i", "text", "lemma", "subject_word", "sentence",
                   "sentence_marked", "part", "version"]
    if not len(cand):
        return pd.DataFrame(columns=cols)
    sents = rebuild_sentences(cand, parses)
    items = cand.merge(sents, on=KEYS)
    if len(items) != len(cand):
        raise RuntimeError("rebuilding the candidates' sentences changed the row count")
    items = mark_target(items)
    items["part"] = part
    items["version"] = version
    items["item_id"] = item_ids(items, part, version)
    if feature == "animate_verb_inanimate_subject":
        items["subject_word"] = [CODE_SPAN_TEXT if u == "CODE" else w
                                 for w, u in zip(items["subj_lemma"], items["subj_upos"])]
    else:
        items["subject_word"] = ""
    return items[cols].reset_index(drop=True)


def to_judge_items(items: pd.DataFrame, feature: str) -> list[JudgeItem]:
    return [JudgeItem(item_id=r.item_id, feature=feature, sentence=r.sentence,
                      marked=r.sentence_marked, target=r.text, lemma=r.lemma,
                      subject=r.subject_word or "", doc_id=str(r.run_id),
                      version=r.version, sentence_id=int(r.sentence_id),
                      token_index=int(r.i))
            for r in items.itertuples(index=False)]
