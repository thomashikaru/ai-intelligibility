"""The included sample: a small slice of the paper's corpus, for the quickstart and tests.

The sample holds turn-final replies from the chat and coding conversations and essays
on the PERSUADE prompts, written by the paper's models, together with what is needed to
reproduce the paper's numbers on them without a GPU, a paid key or a built reference:

* `documents.jsonl.gz`: the texts, with model, setting, conversation and prompt;
* `translations.parquet`: their saved round trips (NLLB-200 and TranslateGemma, via
  Japanese and Russian), so `round_trip.use_saved` skips translation;
* `jev_answers.parquet`: the paper's judge answers for the sample's candidates, where
  they exist, so `judge.use_saved` replays them;
* `surprisal_kenlm.parquet`: the paper's KenLM trigram surprisals for the sample's
  trigrams (`ngram_surprisal: {lm: table}`);
* `reference/<tier>/attested_2gram.npy`: the sample's bigram types that occur in each
  reference corpus (a slice of the full index, valid for the sample only).

    cfg = aii.sample_config("results/sample")
    result = aii.run(cfg)
"""
from __future__ import annotations

import gzip
import json

from .resources import package_data


def load_sample_documents():
    from .io.readers import Document
    path = package_data("sample/documents.jsonl.gz")
    if not path.exists():
        raise FileNotFoundError(f"the sample corpus is missing from the install ({path})")
    docs = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs.append(Document(
                doc_id=r["doc_id"], text=r["text"], register=r["register"],
                meta={"model": r["model"], "setting": r["setting"],
                      "conversation_id": r["conversation_id"], "prompt": r.get("prompt", "")},
                headings=tuple(r.get("headings") or ()),
                mask_spans=tuple(tuple(s) for s in (r.get("mask_spans") or ()))))
    return docs


def sample_config(output_dir: str = "results/sample", features="all", **overrides):
    """A config that runs the included sample with every saved resource: no translation,
    no judge requests, the paper's KenLM surprisals and reference attestation."""
    from .config import Config
    cfg = {
        "output_dir": output_dir,
        "data": {"kind": "sample", "cluster_col": "conversation_id"},
        "features": features if isinstance(features, str) else list(features),
        "round_trip": {"enabled": True, "use_saved": True,
                       "translations": [{"translator": "nllb", "pivot": "jpn_Jpan"},
                                        {"translator": "nllb", "pivot": "rus_Cyrl"},
                                        {"translator": "tgemma", "pivot": "jpn_Jpan"},
                                        {"translator": "tgemma", "pivot": "rus_Cyrl"}]},
        "judge": {"provider": "none", "use_saved": True},
    }
    if features == "all" or (not isinstance(features, str) and "ngram_surprisal" in features):
        if isinstance(cfg["features"], str):
            cfg["features"] = ["dependency_length", "object_relatives", "noun_stacks",
                               "unattested_bigrams", {"ngram_surprisal": {"lm": "table"}},
                               "denominal_verbs", "animate_verb_inanimate_subject"]
    for k, v in overrides.items():
        cfg[k] = v
    return Config.from_dict(cfg)
