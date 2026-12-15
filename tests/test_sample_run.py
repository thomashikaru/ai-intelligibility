"""End to end on the included sample: every stage, every version; the per-sentence table
equals the paper's, and the replayed judge answers give the paper's judged counts."""
import numpy as np
import pandas as pd
import pytest

import golden as G
import ai_intelligibility as aii


@pytest.fixture(scope="module")
def result(tmp_path_factory):
    from ai_intelligibility import resources as R
    if not R.parser_installed():
        pytest.skip("en_core_web_trf not installed")
    if not R.lexicons_ok():
        pytest.skip("lexicons not downloaded")
    return aii.run(aii.sample_config(str(tmp_path_factory.mktemp("sample"))), log=lambda *a: None)


@pytest.mark.slow
def test_counts_equal_paper(result):
    ps = result.per_sentence
    gold = pd.read_parquet(G.DATA / "golden_counts.parquet")
    m = ps.merge(gold, on=["version", "doc_id", "sentence_id"], suffixes=("", "_g"))
    assert len(m) == len(ps) == len(gold)
    for c in ("n_parse_tokens", "n_rel_obj_full", "n_rel_obj_contact", "n_stack_deep",
              "n_ngram_tokens_2g", "n_unattested_2g", "n_ngram_tokens_3g", "sum_surprisal_3g",
              "dl_arcs_21_30", "dl_arcsum_6_10"):
        assert np.allclose(m[c].astype(float), m[c + "_g"].fillna(0).astype(float)), c


@pytest.mark.slow
def test_judged_counts_equal_paper(result):
    o = result.per_sentence[result.per_sentence["version"] == "original"]
    o = o[o["doc_id"].str.startswith("essay")].set_index(["doc_id", "sentence_id"])
    gold = pd.read_parquet(G.DATA / "golden_judged.parquet")
    for f, k in (("denominal_verbs", "k_denominal"),
                 ("animate_verb_inanimate_subject", "k_animverb")):
        g = gold[gold["feature"] == f].set_index(["doc_id", "sentence_id"])["k"]
        j = o[[k]].join(g).fillna({"k": 0})
        assert (j[k] == j["k"]).all(), f


@pytest.mark.slow
def test_outputs(result):
    out = result.out_dir
    for f in ("per_sentence.parquet", "per_doc.csv", "summary.csv",
              "round_trip_contrast.csv", "manifest.json", "figures/original.png",
              "figures/round_trip_nllb_jpn_Jpan.pdf", "figures/figure_values.csv"):
        assert (out / f).exists(), f
    s = result.summary(by="setting", n_boot=50)
    essay = s[(s["setting"] == "essay") & (s["measure"] == "denominal_verbs")]
    assert np.isfinite(essay["value"]).all()
    chat = s[(s["setting"] == "chat") & (s["measure"] == "denominal_verbs")]
    assert chat["value"].isna().all()          # no saved answers for chat: not reported
    c = result.round_trip_contrast(by="setting", n_boot=50)
    assert {"diff", "p", "p_bh", "delta_sd"} <= set(c.columns)
