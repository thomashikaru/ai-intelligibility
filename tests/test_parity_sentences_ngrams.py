"""The toolkit reproduces the paper's sentence table and n-gram counts exactly, for the
original text and all four round trips (stored back-translations; no models needed)."""
import numpy as np
import pandas as pd
import pytest

import golden as G
from ai_intelligibility.config import REGISTER_TIER
from ai_intelligibility.ngrams import build_ngram_tokens, sentence_ngram_counts
from ai_intelligibility.reference.index import AttestationIndex
from ai_intelligibility.resources import package_data
from ai_intelligibility.roundtrip.versions import round_trip_sentences
from ai_intelligibility.sample import load_sample_documents
from ai_intelligibility.sentences import build_sentences

S = ["run_id", "turn_idx", "sentence_id"]


def test_sentence_table_matches_paper():
    mine = build_sentences(load_sample_documents())
    gold = G.sentences()
    m = mine.merge(gold, on=S, suffixes=("", "_g"), how="outer", indicator=True)
    assert (m["_merge"] == "both").all()
    for c in ("text", "segment_kind", "segment_id"):
        assert (m[c] == m[c + "_g"]).all(), c
    for c in ("placeholders", "standins"):
        assert all(list(a) == list(b) for a, b in zip(m[c], m[c + "_g"])), c


def version_sentences(v):
    sents = G.sentences()
    if v == "original":
        return sents
    tr = pd.read_parquet(package_data("sample/translations.parquet"))
    tr = tr[tr["version"] == v].rename(columns={"doc_id": "run_id"}).assign(turn_idx=0)
    return round_trip_sentences(sents, sents[S + ["text", "placeholders"]].merge(
        tr[S + ["back"]], on=S))


@pytest.mark.parametrize("version", G.VERSIONS)
def test_ngram_counts_match_paper(version):
    vs = version_sentences(version)
    tok = build_ngram_tokens(vs)
    surp = pd.read_parquet(package_data("sample/surprisal_kenlm.parquet"))
    parts = []
    for reg, ids in vs.drop_duplicates("run_id").groupby("register")["run_id"]:
        t = tok[tok["run_id"].isin(set(ids))]
        kept = t[~((t["n"] > 1) & t["in_standin"])]
        tier = REGISTER_TIER[reg]
        idx = AttestationIndex.load(package_data(f"sample/reference/{tier}/attested_2gram.npy"))
        st = surp[surp["tier"] == tier]
        parts.append(sentence_ngram_counts(
            t[t["n"] > 1], {2: idx.attested(kept.loc[kept["n"] == 2, "gram"].tolist())},
            dict(zip(st["gram"], st["surprisal_bits"]))))
    mine = vs[S].merge(pd.concat(parts), on=S, how="left")
    gold = G.counts()
    m = mine.merge(gold[gold["version"] == version], on=S, suffixes=("", "_g"))
    assert len(m) == len(vs)
    for c in ("n_ngram_tokens_2g", "n_unattested_2g", "n_ngram_tokens_3g"):
        assert np.array_equal(m[c].fillna(0).to_numpy(float),
                              m[c + "_g"].fillna(0).round().to_numpy(float)), c
    assert np.allclose(m["sum_surprisal_3g"].fillna(0), m["sum_surprisal_3g_g"].fillna(0),
                       rtol=1e-9, atol=1e-6)
