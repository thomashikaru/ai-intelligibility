"""The pinned parser reproduces the paper's parses (a sample of sentences)."""
import pytest

import golden as G


@pytest.mark.slow
def test_parser_reproduces_stored_parses():
    from ai_intelligibility import resources as R
    if not R.parser_installed():
        pytest.skip("en_core_web_trf not installed")
    from ai_intelligibility.measure import build_parses
    from ai_intelligibility.parse import load_nlp
    s = G.sentences()
    ids = sorted(s["run_id"].unique())[::12]
    sub = s[s["run_id"].isin(ids)]
    mine = build_parses(sub, load_nlp(), log=lambda *a: None)
    gold = G.parses("original")
    gold = gold[gold["run_id"].isin(ids)]
    keys = ["run_id", "sentence_id", "i"]
    m = mine.merge(gold, on=keys, suffixes=("", "_g"))
    assert len(m) == len(gold) == len(mine)
    for c in ("text", "upos", "dep", "head_i", "lemma"):
        agree = (m[c] == m[c + "_g"]).mean()
        assert agree > 0.995, (c, agree)
