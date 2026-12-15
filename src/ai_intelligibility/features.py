"""The paper's seven features: what each needs, what it counts, and how it is pooled.

Every feature writes **counts and exposures** per sentence (never only a rate), and its
headline value is pooled over whatever rows are grouped: a sum of numerators over a sum
of denominators. `MEASURES` lists the values `Result.summary` reports.

| feature                         | per-sentence columns                        | measure (pooled)                            |
|---------------------------------|---------------------------------------------|---------------------------------------------|
| dependency_length               | dl_arcsum_<band>, dl_arcs_<band>            | mean arc length, standardized to Wikipedia's mix of sentence lengths |
| object_relatives                | n_rel_obj_full, n_rel_obj_contact, n_parse_tokens | per 1,000 parsed words, with / without a relativizer |
| noun_stacks                     | n_stack_deep, n_parse_tokens                | common-noun stacks of >= 3 per 1,000 parsed words |
| unattested_bigrams              | n_unattested_2g, n_ngram_tokens_2g          | per 1,000 bigrams                           |
| ngram_surprisal                 | sum_surprisal_3g, n_ngram_tokens_3g         | perplexity: 2 ** (mean trigram surprisal)   |
| denominal_verbs                 | n_denominal_cand, k_denominal, n_sentences  | judged instances per 1,000 sentences        |
| animate_verb_inanimate_subject  | n_animverb_cand, k_animverb, n_sentences    | judged instances per 1,000 sentences        |

Without a judge, the two judged features report their candidate rates
(`*_candidates`), which are upper bounds, not the paper's measure.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from . import stats as ST
from .resources import package_data

LENGTH_BANDS = (5, 10, 15, 20, 30)


def band_labels() -> list[str]:
    lows = (1,) + tuple(b + 1 for b in LENGTH_BANDS[:-1])
    return [f"{lo}_{hi}" for lo, hi in zip(lows, LENGTH_BANDS)]


@lru_cache(maxsize=1)
def dl_standard_weights() -> np.ndarray:
    """Wikipedia's share of dependency arcs in each sentence-length band (the standard
    population of the direct standardization)."""
    d = json.loads(package_data("dl_standard.json").read_text())
    return np.asarray([d["weights"][b] for b in band_labels()], dtype=float)


@dataclass(frozen=True)
class Measure:
    id: str
    feature: str
    label: str
    units: str
    value: ST.Pooled = field(compare=False)
    columns: tuple[str, ...] = ()
    judged: bool = False


def _measures() -> list[Measure]:
    bl = band_labels()
    w = dl_standard_weights()
    return [
        Measure("dependency_length", "dependency_length",
                "dependency length, length-standardized", "words per dependency",
                ST.standardized([f"dl_arcsum_{b}" for b in bl], [f"dl_arcs_{b}" for b in bl], w),
                tuple([f"dl_arcsum_{b}" for b in bl] + [f"dl_arcs_{b}" for b in bl])),
        Measure("object_relatives_full", "object_relatives",
                "object relatives with a relativizer", "per 1,000 parsed words",
                ST.rate_per_1k("n_rel_obj_full", "n_parse_tokens"),
                ("n_rel_obj_full", "n_parse_tokens")),
        Measure("object_relatives_reduced", "object_relatives",
                "object relatives without a relativizer", "per 1,000 parsed words",
                ST.rate_per_1k("n_rel_obj_contact", "n_parse_tokens"),
                ("n_rel_obj_contact", "n_parse_tokens")),
        Measure("noun_stacks", "noun_stacks", "noun stacks (3 or more nouns)",
                "per 1,000 parsed words", ST.rate_per_1k("n_stack_deep", "n_parse_tokens"),
                ("n_stack_deep", "n_parse_tokens")),
        Measure("unattested_bigrams", "unattested_bigrams", "unattested bigrams",
                "per 1,000 bigrams", ST.rate_per_1k("n_unattested_2g", "n_ngram_tokens_2g"),
                ("n_unattested_2g", "n_ngram_tokens_2g")),
        Measure("ngram_surprisal", "ngram_surprisal", "n-gram perplexity",
                "perplexity (trigrams)", ST.perplexity("sum_surprisal_3g", "n_ngram_tokens_3g"),
                ("sum_surprisal_3g", "n_ngram_tokens_3g")),
        Measure("denominal_verbs", "denominal_verbs", "denominal verbs",
                "per 1,000 sentences", ST.rate_per_1k("k_denominal", "n_sentences"),
                ("k_denominal", "n_sentences"), judged=True),
        Measure("animate_verb_inanimate_subject", "animate_verb_inanimate_subject",
                "animate-subject verbs, inanimate subjects", "per 1,000 sentences",
                ST.rate_per_1k("k_animverb", "n_sentences"), ("k_animverb", "n_sentences"),
                judged=True),
        Measure("denominal_verbs_candidates", "denominal_verbs",
                "denominal verb candidates (unjudged)", "per 1,000 sentences",
                ST.rate_per_1k("n_denominal_cand", "n_sentences"),
                ("n_denominal_cand", "n_sentences")),
        Measure("animate_verb_inanimate_subject_candidates", "animate_verb_inanimate_subject",
                "animate-verb candidates (unjudged)", "per 1,000 sentences",
                ST.rate_per_1k("n_animverb_cand", "n_sentences"),
                ("n_animverb_cand", "n_sentences")),
    ]


@lru_cache(maxsize=1)
def measures() -> tuple[Measure, ...]:
    return tuple(_measures())


def measures_for(features: list[str], judged: bool) -> list[Measure]:
    """The measures to report for the features run; candidate rates are reported for the
    judged features only when there is no judge."""
    out = []
    for m in measures():
        if m.feature not in features:
            continue
        if m.feature in ("denominal_verbs", "animate_verb_inanimate_subject"):
            is_cand = m.id.endswith("_candidates")
            if judged == is_cand:
                continue
        out.append(m)
    return out


def measure(mid: str) -> Measure:
    for m in measures():
        if m.id == mid:
            return m
    raise KeyError(mid)
