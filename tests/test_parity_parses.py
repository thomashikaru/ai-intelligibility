"""Given the paper's parses, the detectors reproduce the paper's per-sentence counts and
judge candidates exactly (deterministic: no parser in the loop)."""
import numpy as np
import pandas as pd
import pytest

import golden as G
from ai_intelligibility.config import DETECTOR_SEGMENTS
from ai_intelligibility.measure import detector_parses, parse_counts

S = ["run_id", "turn_idx", "sentence_id"]
NEED = {"dependency_length", "object_relatives", "noun_stacks"}


@pytest.mark.parametrize("version", G.VERSIONS)
def test_parse_counts_match_paper(version):
    sents, p = G.sentences(), G.parses(version)
    parts = [parse_counts(g, p[p["run_id"].isin(set(g["run_id"]))], DETECTOR_SEGMENTS[reg],
                          NEED) for reg, g in sents.groupby("register")]
    mine = pd.concat(parts)
    gold = G.counts()
    m = mine.merge(gold[gold["version"] == version], on=S, suffixes=("", "_g"))
    assert len(m) == len(sents)
    cols = ["n_parse_tokens", "n_rel_obj_full", "n_rel_obj_contact", "n_stack_deep"] + \
        [c for c in mine.columns if c.startswith("dl_")]
    for c in cols:
        assert np.allclose(m[c].astype(float), m[c + "_g"].fillna(0).astype(float)), c


def _essay_parses():
    s, p = G.sentences(), G.parses("original")
    ess = set(s.loc[s["register"] == "essay", "run_id"])
    return detector_parses(p[p["run_id"].isin(ess)], "prose")


def _gold_keys(feature):
    j = pd.read_parquet(G.DATA.parent.parent / "src/ai_intelligibility/data/sample/jev_answers.parquet")
    j = j[j["feature"] == feature]
    return set(zip(j["doc_id"], j["sentence_id"], j["token_index"]))


def test_denominal_candidates_match_paper():
    from ai_intelligibility.detectors import marked_usage as MU
    from ai_intelligibility.resources import package_data
    c = MU.denominal_candidates(_essay_parses(),
                                pd.read_parquet(package_data("profiles/wikipedia.parquet")))
    assert set(zip(c["run_id"], c["sentence_id"], c["i"])) == _gold_keys("denominal_verbs")


@pytest.mark.lexicons
def test_animverb_candidates_match_paper():
    from ai_intelligibility.detectors import marked_usage as MU
    c = MU.animverb_table(_essay_parses(), log=lambda *a: None)
    assert set(zip(c["run_id"], c["sentence_id"], c["i"])) == \
        _gold_keys("animate_verb_inanimate_subject")


def test_loop_rule_matches_paper():
    from ai_intelligibility.resources import package_data
    from ai_intelligibility.roundtrip.loops import is_loop
    tr = pd.read_parquet(package_data("sample/translations.parquet"))
    src = pd.read_parquet(G.DATA / "golden_sentences.parquet")[["doc_id", "sentence_id", "text"]]
    m = tr.merge(src, on=["doc_id", "sentence_id"])
    mine = {tuple(r) for r in m.loc[[is_loop(a, b) for a, b in zip(m["text"], m["back"])],
                                     ["doc_id", "sentence_id", "version"]].to_numpy()}
    gold = {tuple(r) for r in pd.read_parquet(G.DATA / "golden_loops.parquet").to_numpy()}
    assert mine == gold and len(gold) > 0
