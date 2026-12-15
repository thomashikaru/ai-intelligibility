"""Helpers shared by the parity tests: the paper's stored data for the sample, in the
toolkit's internal layout (run_id = document id, turn_idx = 0)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"
VERSIONS = ["original", "rt:nllb:jpn_Jpan", "rt:nllb:rus_Cyrl", "rt:tgemma:jpn_Jpan",
            "rt:tgemma:rus_Cyrl"]


def _internal(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop(columns=[c for c in ("run_id", "turn_idx") if c in df.columns])
    df = df.rename(columns={"doc_id": "run_id"})
    df.insert(1, "turn_idx", 0)
    return df


@lru_cache(maxsize=1)
def sentences() -> pd.DataFrame:
    s = _internal(pd.read_parquet(DATA / "golden_sentences.parquet"))
    reg = {**{d: "essay" for d in s.loc[s["setting"] == "essay", "run_id"]},
           **{d: st for d, st in zip(s["run_id"], s["setting"]) if st != "essay"}}
    s["register"] = s["run_id"].map(reg)
    return s


@lru_cache(maxsize=None)
def parses(version: str) -> pd.DataFrame:
    p = pd.read_parquet(DATA / "golden_parses.parquet")
    p = p[p["version"] == version].drop(columns=["version", "corpus"])
    return _internal(p).reset_index(drop=True)


@lru_cache(maxsize=1)
def counts() -> pd.DataFrame:
    return _internal(pd.read_parquet(DATA / "golden_counts.parquet"))
