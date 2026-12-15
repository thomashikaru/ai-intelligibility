"""N-grams of the measured text: extraction, attestation and surprisal.

Every n-gram is built by `tokenize.iter_ngrams`, which never lets an n-gram cross a
boundary (a sentence end, a dropped inline code span, a heading or list item). Grams are
the tokenizer's *match forms*: lowercased, curly apostrophes straightened, digit runs
replaced by `<NUM>`. The reference corpora were counted with the same tokenizer, so a
gram and its reference entry are the same string.

Two per-sentence quantities feed the paper's n-gram measures:

* **unattested bigrams**: bigram tokens whose type never occurs in the register-matched
  reference corpus (`reference.index.AttestationIndex`), over all bigram tokens;
* **trigram surprisal**: -log2 p(w3 | w1 w2) under a language model, summed over trigram
  tokens; the paper reports 2 ** (mean surprisal), the perplexity. The paper's model is a
  modified-Kneser-Ney trigram KenLM model per reference corpus; GPT-2 (or any Hugging
  Face causal LM) is a download-free substitute that is not the paper's measure.

Windows that touch a masked span (a stand-in name in an essay) are left out of every
order above 1.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd

from .text.prose import Segment
from .text.tokenize import (Sentence, Token, _sentence_spans, _tokenize_span, iter_ngrams,
                            tokenize_document)

ORDERS = (2, 3)
LN2 = math.log(2.0)
LOG2_10 = math.log2(10.0)
GPT2_MODEL = "gpt2"

_IDENTIFIER_CHARS = re.compile(r"[_.]")
_HYPHEN_CHARS = set("-‐‑‒")


def _identifier_ish(token: str) -> bool:
    """Residual identifiers: underscore/dot survivors, plus stray single letters
    (*the o k* is `O(k)` after the parentheses tokenize away). `a` and `i` stay."""
    if _IDENTIFIER_CHARS.search(token):
        return True
    return len(token) == 1 and token.isalpha() and token not in ("a", "i")


def _join_kinds(text: str, toks: tuple[Token, ...]) -> tuple[bool, bool]:
    """Does any adjacent pair in this n-gram sit across a split hyphen / slash?"""
    hyphen = slash = False
    for a, b in zip(toks, toks[1:]):
        joiner = text[a.char_end:b.char_start]
        if a.is_hyphenated and b.is_hyphenated and any(c in _HYPHEN_CHARS for c in joiner):
            hyphen = True
        if a.is_slash and b.is_slash and "/" in joiner:
            slash = True
    return hyphen, slash


def sentence_tokens(text: str, kind: str, placeholders=()) -> list[list[Token]]:
    """Tokens of one sentence's text, re-segmented with the same segmenter, so a
    translation that came back as two sentences gives two (n-grams never cross)."""
    seg = Segment(kind=kind, text=text, spans=[(0, len(text), 0)],
                  placeholders=[int(p) for p in placeholders])
    return [t for k, (a, b) in enumerate(_sentence_spans(text))
            for t in [_tokenize_span(seg, a, b, Counter(), first_in_segment=(k == 0))] if t]


def build_ngram_tokens(sents: pd.DataFrame, orders=(1, 2, 3)) -> pd.DataFrame:
    """One row per n-gram token, per sentence of a sentence table.

    `in_standin` marks a window touching a masked word (`standins` column)."""
    rows = []
    has_standins = "standins" in sents.columns
    for s in sents.itertuples(index=False):
        standin = ({w for name in s.standins for w in str(name).split()}
                   if has_standins and s.standins is not None and len(s.standins) else set())
        ph = getattr(s, "placeholders", None)
        ph = () if ph is None else list(ph)
        parts = [Sentence(s.sentence_id, s.segment_id, s.segment_kind, toks)
                 for toks in sentence_tokens(s.text, s.segment_kind, ph)]
        for n in orders:
            for g in iter_ngrams(parts, n=n):
                hyphen, slash = (_join_kinds(s.text, g) if n > 1
                                 else (g[0].is_hyphenated, g[0].is_slash))
                rows.append((s.run_id, s.turn_idx, n, s.sentence_id,
                             " ".join(t.token for t in g), hyphen, slash,
                             any(t.is_num for t in g),
                             any(_identifier_ish(t.token) for t in g),
                             any(t.surface in standin for t in g)))
    return pd.DataFrame(rows, columns=[
        "run_id", "turn_idx", "n", "sentence_id", "gram", "hyphen_join", "slash_join",
        "contains_num", "has_identifier", "in_standin"])


def document_grams(md_text: str, order: int) -> Iterator[str]:
    """Every n-gram string of one document (for building a custom reference)."""
    for g in iter_ngrams(tokenize_document(md_text), n=order):
        yield " ".join(t.token for t in g)


# --------------------------------------------------------------------------------------
# Language models: gram -> surprisal of the last word given the rest, in bits
# --------------------------------------------------------------------------------------

def kenlm_surprisal(binary: Path | str, grams: list[str]) -> dict[str, float]:
    """KenLM (the paper's model): `full_scores(gram, bos=False, eos=False)`, so the last
    score is exactly -log p(w_n | w_1..n-1) with whatever backoff the model needed."""
    import kenlm

    model = kenlm.Model(str(binary))
    out: dict[str, float] = {}
    for gram in dict.fromkeys(grams):
        scores = list(model.full_scores(gram, bos=False, eos=False))
        out[gram] = -scores[-1][0] * LOG2_10
    return out


def _torch_device(device: str | None) -> str:
    if device and device != "auto":
        return device
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def hf_surprisal(grams: list[str], model_name: str = GPT2_MODEL, batch_size: int = 64,
                 device: str | None = None) -> dict[str, float]:
    """A Hugging Face causal LM (GPT-2 by default) in place of KenLM: the same quantity,
    -log2 p(w_n | w_1..n-1), the n-gram scored on its own with no surrounding text.

    The string is preceded by the model's BOS token and each word by a space; a last word
    the model splits into several pieces gets the sum of their surprisals. `<NUM>` is
    given to the model as `0`."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = _torch_device(device)
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(dev).eval()
    bos = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id
    pad = tok.eos_token_id if tok.eos_token_id is not None else 0

    items = []
    for gram in dict.fromkeys(grams):
        words = gram.replace("<NUM>", "0").split()
        ctx = tok(" " + " ".join(words[:-1]), add_special_tokens=False)["input_ids"] \
            if len(words) > 1 else []
        tgt = tok(" " + words[-1], add_special_tokens=False)["input_ids"]
        items.append((gram, [bos] + ctx + tgt, len(tgt)))
    items.sort(key=lambda x: len(x[1]))

    out: dict[str, float] = {}
    with torch.no_grad():
        for b in range(0, len(items), batch_size):
            batch = items[b:b + batch_size]
            width = max(len(ids) for _, ids, _ in batch)
            ids = torch.full((len(batch), width), pad, dtype=torch.long)
            mask = torch.zeros((len(batch), width), dtype=torch.long)
            for r, (_, seq, _) in enumerate(batch):
                ids[r, :len(seq)] = torch.tensor(seq)
                mask[r, :len(seq)] = 1
            logits = model(input_ids=ids.to(dev), attention_mask=mask.to(dev)).logits
            logp = torch.log_softmax(logits.float(), dim=-1).cpu()
            for r, (gram, seq, n_tgt) in enumerate(batch):
                pos = range(len(seq) - n_tgt, len(seq))
                nats = -sum(float(logp[r, p - 1, seq[p]]) for p in pos)
                out[gram] = nats / LN2
    return out


def table_surprisal(path: Path | str, grams: list[str]) -> dict[str, float]:
    """Precomputed surprisals from a table with `gram` and `surprisal_bits` columns
    (the included sample uses this to reproduce the paper's KenLM values offline)."""
    t = pd.read_parquet(path, columns=["gram", "surprisal_bits"]).drop_duplicates("gram")
    lut = dict(zip(t["gram"], t["surprisal_bits"]))
    missing = [g for g in dict.fromkeys(grams) if g not in lut]
    if missing:
        raise KeyError(f"{len(missing)} grams have no precomputed surprisal, e.g. "
                       f"{missing[:3]}")
    return {g: float(lut[g]) for g in dict.fromkeys(grams)}


# --------------------------------------------------------------------------------------
# Per-sentence counts
# --------------------------------------------------------------------------------------

def sentence_ngram_counts(tokens: pd.DataFrame, attested: dict[int, np.ndarray] | None,
                          surprisal: dict[str, float] | None,
                          keys=("run_id", "turn_idx", "sentence_id")) -> pd.DataFrame:
    """Per sentence: bigram and trigram slots, unattested bigrams, summed trigram
    surprisal. `attested[2]` is a boolean array aligned with the bigram rows of `tokens`
    (after the masked-window filter); `surprisal` maps trigram strings to bits."""
    keys = list(keys)
    kept = tokens[~((tokens["n"] > 1) & tokens["in_standin"])]
    out = []
    bi = kept[kept["n"] == 2]
    c = bi.groupby(keys).size().rename("n_ngram_tokens_2g")
    out.append(c)
    if attested is not None:
        un = bi.assign(_u=~attested[2]).groupby(keys)["_u"].sum().rename("n_unattested_2g")
        out.append(un.astype(int))
    tri = kept[kept["n"] == 3]
    out.append(tri.groupby(keys).size().rename("n_ngram_tokens_3g"))
    if surprisal is not None:
        s = tri["gram"].map(surprisal)
        if s.isna().any():
            raise ValueError("a trigram has no surprisal")
        out.append(tri.assign(_s=s).groupby(keys)["_s"].sum().rename("sum_surprisal_3g"))
    return pd.concat(out, axis=1).reset_index() if out else pd.DataFrame(columns=keys)
