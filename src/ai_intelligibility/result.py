"""What a run returns: per-sentence and per-document tables, and their summaries.

    result.per_sentence            one row per (version, document, sentence): counts
    result.per_doc()               the same counts summed per (version, document)
    result.summary(by="model")     pooled values with 95% cluster-bootstrap intervals
    result.round_trip_contrast(by="model")
                                   original vs each round trip, paired test, SD units

Counts are kept, not rates, so any grouping pools correctly. `summary` and
`round_trip_contrast` use the paper's definitions (`features.MEASURES`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats as ST
from .features import measures_for

KEYS = ["version", "doc_id"]


class Result:
    def __init__(self, per_sentence: pd.DataFrame, documents: pd.DataFrame, config,
                 judged: bool, out_dir: Path | None = None):
        self.per_sentence = per_sentence
        self.documents = documents
        self.config = config
        self.judged = judged
        self.out_dir = Path(out_dir) if out_dir else None

    @classmethod
    def load(cls, out_dir: str | Path) -> "Result":
        from .config import Config
        out = Path(out_dir)
        man = json.loads((out / "manifest.json").read_text())
        cfg = Config.from_dict(man["config"])
        ps = pd.read_parquet(out / "per_sentence.parquet")
        docs = pd.read_parquet(out / "documents.parquet")
        return cls(ps, docs, cfg, judged=any(c.startswith("k_") for c in ps.columns),
                   out_dir=out)

    # ------------------------------------------------------------------ tables

    @property
    def group_cols(self) -> list[str]:
        return [c for c in self.documents.columns
                if c not in ("doc_id", "register", "cluster", "stratum")]

    def _measures(self):
        feats = self.config.feature_ids()
        ms = measures_for(feats, self.judged)
        return [m for m in ms if all(c in self.per_sentence.columns for c in m.columns)]

    def per_doc(self, matched: bool = False) -> pd.DataFrame:
        """Counts summed per (version, document). `matched=True` leaves out the
        sentences whose round trip loops (in every version), as round-trip comparisons
        do; the default keeps every sentence, as single-version summaries do."""
        ps = self.per_sentence
        if matched and "in_loop" in ps:
            ps = ps[~ps["in_loop"]]
        num = [c for c in ps.columns if c.startswith(("n_", "k_", "dl_", "sum_"))]
        d = ps.groupby(KEYS, sort=False)[num].sum(min_count=1).reset_index()
        d = d.merge(self.documents, on="doc_id", how="left")
        for m in self._measures():
            d[m.id] = _vector_values(m, d)
        return d

    def _rows(self, version: str, matched: bool) -> pd.DataFrame:
        ps = self.per_sentence[self.per_sentence["version"] == version]
        if matched and "in_loop" in ps:
            ps = ps[~ps["in_loop"]]
        return ps.merge(self.documents, on="doc_id", how="left")

    def summary(self, by: str | list[str] | None = None, version: str = "original",
                n_boot: int = ST.N_BOOT, ci: float = ST.CI, matched: bool = False
                ) -> pd.DataFrame:
        """Pooled value per group and measure, with a cluster-bootstrap interval.

        Clusters are the documents' `cluster` (the conversation for chat transcripts, the
        document otherwise); `stratum` (e.g. the essay prompt), if set, is resampled
        within."""
        by = [by] if isinstance(by, str) else list(by or [])
        rows_all = self._rows(version, matched)
        strata = "stratum" if (rows_all["stratum"] != "").any() else None
        out = []
        groups = rows_all.groupby(by, sort=True, dropna=False) if by else [((), rows_all)]
        for key, g_all in groups:
            key = key if isinstance(key, tuple) else (key,)
            for m in self._measures():
                if g_all[list(m.columns)].isna().any().any():
                    # Some documents' candidates have no judge answer: a pooled value over
                    # the rest would be biased, so the measure is not reported.
                    out.append({**dict(zip(by, key)), "version": version, "measure": m.id,
                                "label": m.label, "units": m.units, "value": np.nan,
                                "ci_lo": np.nan, "ci_hi": np.nan,
                                "n_docs": int(g_all["doc_id"].nunique()),
                                "n_clusters": int(g_all["cluster"].nunique()),
                                "note": "incomplete judge answers"})
                    continue
                g = g_all
                val = m.value(g)
                draws = ST.boot_pooled(g, m.value, ST.rng_for("summary", version, m.id, *map(str, key)),
                                       cluster="cluster", strata=strata, n_boot=n_boot)
                lo, hi = ST.interval(draws, ci)
                row = {**dict(zip(by, key)), "version": version, "measure": m.id,
                       "label": m.label, "units": m.units, "value": val,
                       "ci_lo": lo, "ci_hi": hi,
                       "n_docs": int(g["doc_id"].nunique()),
                       "n_clusters": int(g["cluster"].nunique())}
                if not np.isfinite(val):
                    row["note"] = ("too little text: some sentence-length band (1-5 ... 21-30 "
                                   "words) has no dependencies" if m.id == "dependency_length"
                                   else "nothing to count in this group")
                out.append(row)
        return pd.DataFrame(out)

    def round_trip_contrast(self, by: str | list[str] | None = None,
                            versions: list[str] | None = None, n_boot: int = ST.N_BOOT
                            ) -> pd.DataFrame:
        """Original vs each round trip, per group and measure, on matched sentences.

        Columns: the original and round-trip values; `diff` (round trip minus original)
        with its delete-one-cluster jackknife SE, t-test p and Benjamini-Hochberg `p_bh`
        (one family per round-trip version, as the paper's figures adjust over one
        figure); `delta_sd`, (original - round trip) divided by the SD of the
        cluster-level values pooled within group x version (the paper's figure 2 scale);
        and a paired bootstrap interval of the difference."""
        by = [by] if isinstance(by, str) else list(by or [])
        rts = versions or sorted(v for v in self.per_sentence["version"].unique()
                                 if v.startswith("rt:"))
        orig = self._rows("original", matched=True)
        strata = "stratum" if (orig["stratum"] != "").any() else None
        out = []
        for v in rts:
            rt = self._rows(v, matched=True)
            for m in self._measures():
                cells = []
                sd = ST.PooledSD()
                g_o = orig.groupby(by, sort=True) if by else [((), orig)]
                rt_groups = dict(iter(rt.groupby(by, sort=True))) if by else {(): rt}
                for key, go in g_o:
                    gr = rt_groups.get(key)
                    if gr is None or not len(gr):
                        continue
                    if go[list(m.columns)].isna().any().any() or \
                            gr[list(m.columns)].isna().any().any():
                        continue          # incomplete judge answers in either version
                    k = key if isinstance(key, tuple) else (key,)
                    for gg in (go, gr):
                        sd.add(ST.unit_values(gg, m.value, "cluster", strata))
                    test = ST.difference_test(go, gr, m.value, "cluster", strata,
                                              ST.rng_for("rt", v, m.id, *map(str, k)),
                                              n_boot=n_boot)
                    cells.append({**dict(zip(by, k)), "version": v, "measure": m.id,
                                  "label": m.label, "original": m.value(go),
                                  "round_trip": m.value(gr), **test})
                for c in cells:
                    c["sd_units"] = sd.sd
                    c["delta_sd"] = (c["original"] - c["round_trip"]) / sd.sd \
                        if sd.sd and np.isfinite(sd.sd) else np.nan
                out.extend(cells)
        df = pd.DataFrame(out)
        if len(df):
            df["p_bh"] = df.groupby("version", group_keys=False)["p"].apply(ST.bh)
        return df

    # ------------------------------------------------------------------ writing

    def write(self, out_dir: str | Path | None = None) -> Path:
        out = Path(out_dir) if out_dir else self.out_dir
        if out is None:
            raise ValueError("no output directory")
        out.mkdir(parents=True, exist_ok=True)
        self.per_sentence.to_parquet(out / "per_sentence.parquet", index=False)
        self.documents.to_parquet(out / "documents.parquet", index=False)
        pdoc = self.per_doc()
        pdoc.to_parquet(out / "per_doc.parquet", index=False)
        pdoc.to_csv(out / "per_doc.csv", index=False)
        by = self.group_cols[:1] or None
        summ = pd.concat([self.summary(by=by, version=v)
                          for v in self.per_sentence["version"].unique()], ignore_index=True)
        summ.to_csv(out / "summary.csv", index=False)
        if (self.per_sentence["version"] != "original").any():
            self.round_trip_contrast(by=by).to_csv(out / "round_trip_contrast.csv", index=False)
        return out


def _vector_values(m, d: pd.DataFrame) -> np.ndarray:
    n, den = m.value.parts(d)
    return np.asarray(m.value.finish(n, den), dtype=float)
