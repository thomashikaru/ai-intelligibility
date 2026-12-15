"""The run: documents -> sentences -> versions -> parses -> counts -> judge -> tables.

    result = aii.run(cfg)              # or: ai-intelligibility run --config cfg.yaml

Stages, each cached under `<output_dir>/stages/`:

    documents   the documents read, and their content hash
    sentences   the sentence table of the original text
    translate   per round trip: the back-translations (resumable, chunked)
    parse       per version: the spaCy parse of every sentence
    ngrams      per version: the n-gram tokens
    counts      per version: per-sentence counts of every feature
    candidates  per version and judged feature: the judge items
    judge       per judged feature: the judge's answers (resumable)

A stage is skipped when its inputs and settings are unchanged (a signature file sits
beside each output), so adding a feature later re-uses the parses, and an interrupted
run picks up where it stopped. Delete `<output_dir>/stages/` to start over.

Outputs in `<output_dir>/`: `per_sentence.parquet`, `per_doc.parquet` / `.csv`,
`summary.csv`, `round_trip_contrast.csv`, `examples/`, `manifest.json`.
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from . import resources as R
from .config import (DETECTOR_SEGMENTS, JUDGED_FEATURES, REGISTER_TIER, Config)
from .io.readers import Document, read_documents
from .sentences import SENT_KEYS, build_sentences

PARSE_FEATURES = ("dependency_length", "object_relatives", "noun_stacks")
NGRAM_FEATURES = ("unattested_bigrams", "ngram_surprisal")
CAND_COL = {"denominal_verbs": "n_denominal_cand",
            "animate_verb_inanimate_subject": "n_animverb_cand"}
K_COL = {"denominal_verbs": "k_denominal", "animate_verb_inanimate_subject": "k_animverb"}


class GateError(RuntimeError):
    """A paid or slow step needs explicit approval (max_usd or --yes)."""


def _sha(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def shard_of(doc_id: str, n: int) -> int:
    return int(hashlib.sha256(doc_id.encode()).hexdigest(), 16) % n


class Run:
    def __init__(self, cfg: Config, documents=None, log=print):
        self.cfg = cfg
        self.log = log
        self._documents_in = documents
        out = Path(cfg.output_dir).expanduser()
        if cfg.compute.shard:
            i, n = cfg.compute.shard.split("/")
            out = out / "shards" / f"shard-{i}-of-{n}"
        self.out = out
        self.stages = out / "stages"
        self.features = cfg.feature_ids()
        self.versions = cfg.versions()
        R.set_cache_dir(cfg.resources.cache_dir)
        R.set_data_dir(cfg.resources.data_dir)
        R.set_reference_dir(cfg.resources.reference_dir)
        R.set_reference_map(cfg.resources.references)
        R.set_lexicon_dir(cfg.resources.lexicon_dir)
        self._nlp = None
        self._unanswered: dict = {}
        self.timings: dict[str, float] = {}
        self.notes: list[str] = []

    # ------------------------------------------------------------------ cache helpers

    def _cached(self, path: Path, signature: dict, build, kind: str = "parquet"):
        sig_path = path.with_suffix(path.suffix + ".sig.json")
        sig = json.dumps(signature, sort_keys=True, default=str)
        if path.exists() and sig_path.exists() and sig_path.read_text() == sig:
            return pd.read_parquet(path) if kind == "parquet" else json.loads(path.read_text())
        t0 = time.time()
        obj = build()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        if kind == "parquet":
            obj.to_parquet(tmp, index=False)
        else:
            tmp.write_text(json.dumps(obj, indent=1, default=str))
        tmp.rename(path)
        sig_path.write_text(sig)
        self.timings[str(path.relative_to(self.out))] = round(time.time() - t0, 1)
        return obj

    def nlp(self):
        if self._nlp is None:
            from .parse import load_nlp
            if self.cfg.compute.device in ("cuda", "auto"):
                try:
                    import spacy
                    if self.cfg.compute.device == "cuda":
                        spacy.require_gpu()
                    else:
                        spacy.prefer_gpu()
                except Exception:  # noqa: BLE001 - CPU parsing is always available
                    pass
            self.log(f"loading parser {self.cfg.compute.parser}")
            self._nlp = load_nlp(self.cfg.compute.parser)
        return self._nlp

    # ------------------------------------------------------------------ preflight

    def preflight(self) -> list[str]:
        """Problems that would stop the run, found before anything slow starts."""
        problems = []
        cfg = self.cfg
        if not R.parser_installed(cfg.compute.parser):
            problems.append(f"spaCy pipeline {cfg.compute.parser!r} is not installed: run "
                            "`ai-intelligibility download parser`")
        if "animate_verb_inanimate_subject" in self.features and not R.lexicons_ok():
            problems.append("WordNet/VerbNet are missing (needed by "
                            "animate_verb_inanimate_subject): run "
                            "`ai-intelligibility download lexicons`")
        rt = cfg.round_trip
        if rt.enabled and not rt.use_saved:
            for mod in ("torch", "transformers", "sentencepiece"):
                try:
                    __import__(mod)
                except ImportError:
                    problems.append(f"round trips need `{mod}`: pip install "
                                    "'ai-intelligibility[roundtrip]'")
        if "ngram_surprisal" in self.features:
            opt = cfg.feature_options("ngram_surprisal")
            if opt.lm == "kenlm":
                try:
                    __import__("kenlm")
                except ImportError:
                    problems.append("ngram_surprisal with lm: kenlm needs the `kenlm` "
                                    "package: pip install 'ai-intelligibility[kenlm]'")
                regs = {cfg.data.register} if cfg.data.register else set(REGISTER_TIER)
                for name in sorted({R.reference_map()[r] for r in regs if r}):
                    if cfg.data.kind != "sample" and R.kenlm_path(name) is None:
                        problems.append(
                            f"ngram_surprisal with lm: kenlm needs a KenLM model of the "
                            f"{name!r} reference (looked in {R.reference_dir()}): build it "
                            "with `ai-intelligibility build-reference`, or use lm: gpt2")
            elif opt.lm == "gpt2":
                for mod in ("torch", "transformers"):
                    try:
                        __import__(mod)
                    except ImportError:
                        problems.append(f"ngram_surprisal with lm: gpt2 needs `{mod}`: "
                                        "pip install 'ai-intelligibility[lm]'")
            elif opt.lm == "table" and not opt.table and cfg.data.kind != "sample":
                problems.append("ngram_surprisal with lm: table needs a table path")
        if "unattested_bigrams" in self.features and cfg.data.kind != "sample":
            ref = cfg.feature_options("unattested_bigrams").reference
            regs = {cfg.data.register} if cfg.data.register else set(REGISTER_TIER)
            names = sorted({R.reference_map()[r] for r in regs if r}) if ref == "auto" \
                else [ref]
            from .reference.corpora import CORPORA
            for name in names:
                if R.reference_index_path(name) is None:
                    how = (f"--corpus {name}" if name in CORPORA
                           else f"--name {name} --input <your corpus files>")
                    problems.append(
                        f"unattested_bigrams needs the {name!r} reference, which has not "
                        f"been built (looked in {R.reference_dir()}): run "
                        f"`ai-intelligibility build-reference {how}`, or drop the feature "
                        "(features: free)")
        if cfg.judge.provider == "typesafe" and any(f in self.features for f in JUDGED_FEATURES) \
                and not cfg.judge.use_saved:
            try:
                __import__("typesafe_sdk")
            except ImportError:
                problems.append("the TypeSafe judge needs `typesafe-sdk`: pip install "
                                "'ai-intelligibility[typesafe]' (or set judge.provider: "
                                "python / none)")
        return sorted(set(problems))

    # ------------------------------------------------------------------ documents

    def documents(self) -> list[Document]:
        if hasattr(self, "_docs"):
            return self._docs
        docs = read_documents(self.cfg.data, self._documents_in)
        if self.cfg.compute.shard:
            i, n = map(int, self.cfg.compute.shard.split("/"))
            docs = [d for d in docs if shard_of(d.doc_id, n) == i]
        self._docs = docs
        self._doc_hash = _sha([[d.doc_id, d.text, d.register, list(d.headings),
                                [list(s) for s in d.mask_spans]] for d in docs])
        return docs

    def doc_table(self) -> pd.DataFrame:
        docs = self.documents()
        cfg = self.cfg.data
        rows = []
        for d in docs:
            meta = dict(d.meta)
            cluster = meta.get(cfg.cluster_col) if cfg.cluster_col else \
                meta.get("conversation_id", d.doc_id)
            rows.append({"doc_id": d.doc_id, "register": d.register,
                         "cluster": str(cluster),
                         "stratum": str(meta.get(cfg.strata_col)) if cfg.strata_col else "",
                         **{k: v for k, v in meta.items()
                            if k not in ("conversation_id",) and k != cfg.cluster_col
                            and k != cfg.strata_col}})
        return pd.DataFrame(rows)

    def sentences(self) -> pd.DataFrame:
        docs = self.documents()
        reg = {d.doc_id: d.register for d in docs}

        def build():
            s = build_sentences(docs)
            s["register"] = s["run_id"].map(reg)
            return s
        return self._cached(self.stages / "sentences.parquet",
                            {"docs": self._doc_hash, "v": __version__}, build)

    # ------------------------------------------------------------------ versions

    def translations(self, version: str) -> pd.DataFrame:
        from .roundtrip.translate import translate_sentences
        from .roundtrip.versions import parse_version
        translator, pivot = parse_version(version)
        sents = self.sentences()
        rt = self.cfg.round_trip
        d = self.stages / "translate" / f"{translator}_{pivot}"
        if rt.use_saved:
            return self._saved_translations(version, sents)

        def build():
            return translate_sentences(
                sents[SENT_KEYS + ["text", "placeholders"]], translator, pivot, d,
                device=self.cfg.compute.device,
                batch_tokens=self.cfg.compute.translate_batch_tokens, log=self.log)
        return self._cached(d / "translations.parquet",
                            {"docs": self._doc_hash, "translator": translator, "pivot": pivot,
                             "v": __version__}, build)

    def _saved_translations(self, version: str, sents: pd.DataFrame) -> pd.DataFrame:
        path = self.cfg.round_trip.saved
        if path is None and self.cfg.data.kind == "sample":
            path = R.package_data("sample/translations.parquet")
        if path is None:
            raise ValueError("round_trip.use_saved needs round_trip.saved: a parquet with "
                             "doc_id, sentence_id, version and back columns")
        t = pd.read_parquet(path)
        t = t[t["version"] == version].rename(columns={"doc_id": "run_id"})
        t["turn_idx"] = 0
        out = sents[SENT_KEYS + ["text", "placeholders"]].merge(
            t[SENT_KEYS + ["back"]], on=SENT_KEYS, how="left")
        if out["back"].isna().any():
            raise ValueError(f"{path}: {int(out['back'].isna().sum())} sentences have no saved "
                             f"{version} translation")
        return out

    def version_sentences(self, version: str) -> pd.DataFrame:
        from .roundtrip.versions import round_trip_sentences
        sents = self.sentences()
        if version == "original":
            return sents
        tr = self.translations(version)
        return round_trip_sentences(sents, tr)

    # ------------------------------------------------------------------ measurement

    def _vdir(self, version: str) -> Path:
        return self.stages / "versions" / version.replace(":", "_")

    def parses(self, version: str) -> pd.DataFrame:
        from .measure import build_parses

        def build():
            self.log(f"parsing {version}")
            return build_parses(self.version_sentences(version), self.nlp(),
                                batch_size=self.cfg.compute.batch_size,
                                n_process=self.cfg.compute.n_process, log=self.log)
        return self._cached(self._vdir(version) / "parses.parquet",
                            {"docs": self._doc_hash, "version": version,
                             "parser": self.cfg.compute.parser, "v": __version__,
                             "rt": self._rt_sig(version)}, build)

    def _rt_sig(self, version: str):
        rt = self.cfg.round_trip
        return None if version == "original" else {"saved": rt.saved, "use_saved": rt.use_saved}

    def ngram_tokens(self, version: str) -> pd.DataFrame:
        from .ngrams import build_ngram_tokens

        return self._cached(self._vdir(version) / "ngram_tokens.parquet",
                            {"docs": self._doc_hash, "version": version, "v": __version__,
                             "rt": self._rt_sig(version)},
                            lambda: build_ngram_tokens(self.version_sentences(version)))

    def parse_counts(self, version: str) -> pd.DataFrame:
        from .measure import parse_counts
        need = sorted(set(self.features) & set(PARSE_FEATURES))

        def build():
            sents = self.version_sentences(version)
            parses = self.parses(version)
            parts = []
            for reg, g in sents.groupby("register"):
                p = parses[parses["run_id"].isin(set(g["run_id"]))]
                parts.append(parse_counts(g, p, DETECTOR_SEGMENTS[reg], set(need)))
            return pd.concat(parts, ignore_index=True)
        return self._cached(self._vdir(version) / "parse_counts.parquet",
                            {"docs": self._doc_hash, "version": version, "need": need,
                             "parser": self.cfg.compute.parser, "v": __version__,
                             "rt": self._rt_sig(version)}, build)

    # -- n-grams

    def _index(self, name: str):
        from .reference.index import AttestationIndex
        sample = R.package_data(f"sample/reference/{name}/attested_2gram.npy")
        if self.cfg.data.kind == "sample" and sample.exists():
            p = sample
        else:
            p = R.reference_index_path(name)
        if p is None:
            raise FileNotFoundError(
                f"the {name!r} reference has not been built (looked in "
                f"{R.reference_dir()}): see `ai-intelligibility build-reference --help`")
        return AttestationIndex.load(p, name=Path(name).name)

    def _tier_for(self, register: str) -> str:
        """The reference the n-gram measures use for a register."""
        opt = self.cfg.feature_options("unattested_bigrams")
        if opt.reference not in ("auto",):
            return opt.reference
        return R.reference_map()[register]

    def surprisal_table(self) -> dict[str, dict[str, float]]:
        """tier (or 'lm') -> gram -> bits, for every trigram of every version."""
        from . import ngrams as NG
        opt = self.cfg.feature_options("ngram_surprisal")
        sents = self.sentences()
        tiers_by_doc = sents.drop_duplicates("run_id").set_index("run_id")["register"] \
            .map(R.reference_map())
        need: dict[str, set[str]] = {}
        for v in self.versions:
            tok = self.ngram_tokens(v)
            tri = tok[(tok["n"] == 3) & ~tok["in_standin"]]
            key = tri["run_id"].map(tiers_by_doc) if opt.lm in ("kenlm", "table") else "lm"
            for tier, g in tri.assign(_t=key).groupby("_t"):
                need.setdefault(tier, set()).update(g["gram"])
        out: dict[str, dict[str, float]] = {}
        for tier, grams in need.items():
            lm_id = {"gpt2": f"hf:{opt.lm_model}", "kenlm": f"kenlm:{tier}",
                     "table": f"table:{tier}"}[opt.lm]
            path = self.stages / "lm" / (lm_id.replace(":", "_").replace("/", "_") + ".parquet")
            have = pd.read_parquet(path) if path.exists() else \
                pd.DataFrame(columns=["gram", "surprisal_bits"])
            todo = sorted(grams - set(have["gram"]))
            if todo:
                self.log(f"surprisal ({lm_id}): {len(todo):,} new trigram types")
                if opt.lm == "gpt2":
                    new = NG.hf_surprisal(todo, opt.lm_model,
                                          device=self.cfg.compute.device)
                elif opt.lm == "kenlm":
                    binary = R.kenlm_path(tier)
                    if binary is None:
                        raise FileNotFoundError(
                            f"the {tier!r} reference has no KenLM model (looked in "
                            f"{R.reference_dir()}): build it with `ai-intelligibility "
                            "build-reference` (without --no-lm), or use "
                            "ngram_surprisal: {lm: gpt2}")
                    new = NG.kenlm_surprisal(binary, todo)
                else:
                    table = opt.table or R.package_data("sample/surprisal_kenlm.parquet")
                    t = pd.read_parquet(table)
                    if "tier" in t.columns:
                        t = t[t["tier"] == tier]
                    lut = dict(zip(t["gram"], t["surprisal_bits"]))
                    miss = [g for g in todo if g not in lut]
                    if miss:
                        raise KeyError(f"{len(miss)} trigrams missing from {table}, e.g. {miss[:3]}")
                    new = {g: float(lut[g]) for g in todo}
                add = pd.DataFrame({"gram": list(new), "surprisal_bits": list(new.values())})
                have = pd.concat([have, add], ignore_index=True)
                path.parent.mkdir(parents=True, exist_ok=True)
                have.to_parquet(path, index=False)
            out[tier] = dict(zip(have["gram"], have["surprisal_bits"]))
        return out

    def ngram_counts(self, version: str, surprisal=None) -> pd.DataFrame:
        from .ngrams import sentence_ngram_counts
        want_un = "unattested_bigrams" in self.features
        want_s = "ngram_surprisal" in self.features
        opt = self.cfg.feature_options("ngram_surprisal")
        sents = self.version_sentences(version)
        tok = self.ngram_tokens(version)
        tok = tok[tok["n"] > 1]
        reg = sents.drop_duplicates("run_id").set_index("run_id")["register"]
        parts = []
        for r, ids in reg.groupby(reg):
            t = tok[tok["run_id"].isin(set(ids.index))]
            kept = t[~((t["n"] > 1) & t["in_standin"])]
            attested = None
            if want_un:
                idx = self._index(self._tier_for(r))
                attested = {2: idx.attested(kept.loc[kept["n"] == 2, "gram"].tolist())}
            surp = None
            if want_s:
                surp = surprisal["lm" if opt.lm == "gpt2" else R.reference_map()[r]]
            parts.append(sentence_ngram_counts(t, attested, surp))
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=SENT_KEYS)

    # -- candidates and judging

    def candidates(self, version: str, feature: str) -> pd.DataFrame:
        from .detectors import marked_usage as MU
        from .judge.items import build_items
        from .measure import detector_parses

        def build():
            self._observe_forms()
            sents = self.version_sentences(version)
            parses = self.parses(version)
            parts = []
            for reg, g in sents.groupby("register"):
                ids = set(g["run_id"])
                p = detector_parses(parses[parses["run_id"].isin(ids)], DETECTOR_SEGMENTS[reg])
                if feature == "denominal_verbs":
                    prof = pd.read_parquet(
                        R.package_data(f"profiles/{REGISTER_TIER[reg]}.parquet"))
                    c = MU.denominal_candidates(p, prof)
                else:
                    c = MU.animverb_table(p, log=lambda *_: None)
                if len(c):
                    parts.append(build_items(c, parses, feature, version))
            if not parts:
                return build_items(pd.DataFrame(), parses, feature, version)
            return pd.concat(parts, ignore_index=True)
        return self._cached(self._vdir(version) / f"items_{feature}.parquet",
                            {"docs": self._doc_hash, "version": version, "f": feature,
                             "parser": self.cfg.compute.parser, "v": __version__,
                             "rt": self._rt_sig(version)}, build)

    def _observe_forms(self) -> None:
        """Every version's finite verb forms, once, before any candidate is built, so a
        computed verb + preposition lift does not depend on the order of the versions."""
        if getattr(self, "_forms_observed", False):
            return
        from .detectors import lexicon as LX
        LX._release_counts.cache_clear()
        for v in self.versions:
            LX.observe_verb_forms(self.parses(v))
        self._forms_observed = True

    def make_judge(self):
        from .judge import NoJudge, PythonJudge
        j = self.cfg.judge
        if j.use_saved or j.provider == "none":
            return NoJudge()
        if j.provider == "typesafe":
            from .judge.typesafe import TypeSafeJudge
            return TypeSafeJudge(self.out / "judge" / "typesafe", model=j.model,
                                 api_key_env=j.api_key_env, concurrency=j.concurrency,
                                 max_retries=j.max_retries, questions=j.questions,
                                 log=self.log)
        return PythonJudge(j.callable, name=j.name)

    def judgements(self, yes: bool = False) -> pd.DataFrame:
        """item_id -> mean P(yes) over the passes, for every judged feature's items."""
        from .judge.items import to_judge_items
        judged = [f for f in self.features if f in JUDGED_FEATURES]
        cols = ["item_id", "feature", "pass", "p", "judge"]
        if not judged or (self.cfg.judge.provider == "none" and not self.cfg.judge.use_saved):
            return pd.DataFrame(columns=cols)
        store = self.out / "judge" / "judgements.parquet"
        have = pd.read_parquet(store) if store.exists() else pd.DataFrame(columns=cols)
        if self.cfg.judge.use_saved:
            return self._saved_judgements(judged)
        judge = self.make_judge()
        work = []
        for f in judged:
            items = pd.concat([self.candidates(v, f) for v in self.versions], ignore_index=True)
            passes = self.cfg.judge.passes.get(f, 1)
            jitems = to_judge_items(items, f)
            for k in range(passes):
                pname = "abcdefghij"[k]
                done = set(have.loc[(have["pass"] == pname) & (have["judge"] == judge.name),
                                    "item_id"])
                todo = [it for it in jitems if it.item_id not in done]
                if todo:
                    work.append((f, pname, todo))
        if work:
            n_items = sum(len(t) for _, _, t in work)
            est = [judge.estimate(t, 1) for _, _, t in work]
            usd = None if any(e.usd is None for e in est) else sum(e.usd for e in est)
            msg = (f"judge {judge.name}: {n_items:,} requests to send "
                   + ("(cost unknown)" if usd is None else f"(projected ${usd:,.2f})"))
            self.log(msg)
            cap = self.cfg.judge.max_usd
            if not yes and (usd is None or cap is None or usd > cap):
                raise GateError(
                    msg + ". Nothing was sent. Set judge.max_usd to at least the projection, "
                    "or pass --yes (yes=True) to approve it.")
            for f, pname, todo in work:
                self.log(f"judging {f}, pass {pname}: {len(todo):,} items")
                ps = judge.judge(todo, pass_name=pname)
                add = pd.DataFrame({"item_id": [it.item_id for it in todo], "feature": f,
                                    "pass": pname, "p": ps, "judge": judge.name})
                add = add[add["p"].notna()]
                have = pd.concat([have, add], ignore_index=True)
                store.parent.mkdir(parents=True, exist_ok=True)
                have.to_parquet(store, index=False)
        return have[have["judge"] == judge.name] if len(have) else have

    def _saved_judgements(self, judged: list[str]) -> pd.DataFrame:
        """Replay the paper's saved Jev answers (the included sample only)."""
        path = R.package_data("sample/jev_answers.parquet")
        if self.cfg.data.kind != "sample" or not path.exists():
            raise ValueError("judge.use_saved replays the paper's answers for the included "
                             "sample only")
        saved = pd.read_parquet(path).rename(columns={"doc_id": "run_id"})
        rows = []
        for f in judged:
            for v in self.versions:
                items = self.candidates(v, f)
                m = items.merge(saved[(saved["feature"] == f) & (saved["version"] == v)],
                                left_on=["run_id", "sentence_id", "i"],
                                right_on=["run_id", "sentence_id", "token_index"], how="inner")
                rows.append(pd.DataFrame({"item_id": m["item_id"], "feature": f,
                                          "pass": m["pass"], "p": m["p"],
                                          "judge": "saved:jev-1.13.0"}))
        return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

    def judged_counts(self, version: str, judgements: pd.DataFrame) -> pd.DataFrame:
        from .judge import YES
        out = None
        for f in [f for f in self.features if f in JUDGED_FEATURES]:
            items = self.candidates(version, f)
            cand = items.groupby(SENT_KEYS).size().rename(CAND_COL[f])
            parts = [cand]
            unanswered_docs: set = set()
            if len(judgements):
                j = judgements[judgements["feature"] == f]
                mean = j.groupby("item_id")["p"].mean()
                hit = items.set_index("item_id").join(mean.rename("_p"), how="inner")
                parts.append(hit[hit["_p"] > YES].groupby(SENT_KEYS).size().rename(K_COL[f]))
                # A document with an unanswered candidate has no judged count: its k is
                # left missing (NaN) rather than counted as zero, and the summaries leave
                # it out of the judged measures.
                missing = items[~items["item_id"].isin(set(mean.index))]
                unanswered_docs = set(missing["run_id"])
                if len(missing):
                    self.notes.append(f"{f}/{version}: {len(missing)} candidates in "
                                      f"{len(unanswered_docs)} documents have no judge "
                                      "answer; those documents' judged counts are missing")
            df = pd.concat(parts, axis=1)
            if K_COL[f] in df.columns:
                df[K_COL[f]] = df[K_COL[f]].fillna(0)
            df.attrs["unanswered"] = unanswered_docs
            self._unanswered[(version, f)] = unanswered_docs
            out = df if out is None else out.join(df, how="outer")
        return out.reset_index() if out is not None else pd.DataFrame(columns=SENT_KEYS)

    # ------------------------------------------------------------------ loops

    def loop_sentences(self) -> pd.DataFrame:
        from .roundtrip.loops import is_loop
        rows = []
        if not (self.cfg.round_trip.enabled and self.cfg.round_trip.drop_loops):
            return pd.DataFrame(columns=SENT_KEYS + ["version"])
        for v in self.versions:
            if v == "original":
                continue
            tr = self.translations(v)
            hit = [is_loop(s, b) for s, b in zip(tr["text"], tr["back"])]
            rows.append(tr.loc[hit, SENT_KEYS].assign(version=v))
        return pd.concat(rows, ignore_index=True) if rows else \
            pd.DataFrame(columns=SENT_KEYS + ["version"])

    # ------------------------------------------------------------------ identity

    def identity_check(self) -> dict:
        """The sentence path's n-gram stream must equal the document-level tokenizer's
        (the round trips are measured through the sentence path)."""
        from collections import Counter

        from .text.tokenize import iter_ngrams, tokenize_document
        tok = self.ngram_tokens("original")
        bad = 0
        n_docs = 0
        for d in self.documents():
            n_docs += 1
            sents = tokenize_document(d.text)
            mine = tok[tok["run_id"] == d.doc_id]
            for n in (1, 2, 3):
                a = Counter(" ".join(t.token for t in g) for g in iter_ngrams(sents, n=n))
                b = Counter(mine.loc[mine["n"] == n, "gram"])
                if a != b:
                    bad += 1
        return {"documents": n_docs, "differing": bad, "pass": bad == 0}

    # ------------------------------------------------------------------ main

    def run(self, until: str | None = None, yes: bool = False):
        from .result import Result
        t0 = time.time()
        problems = self.preflight()
        if problems:
            raise RuntimeError("cannot start:\n  - " + "\n  - ".join(problems))
        self.out.mkdir(parents=True, exist_ok=True)
        docs = self.documents()
        sents = self.sentences()
        self.log(f"{len(docs):,} documents, {len(sents):,} sentences; versions: "
                 f"{', '.join(self.versions)}; features: {', '.join(self.features)}")
        if until == "sentences":
            return None
        for v in self.versions[1:]:
            self.translations(v)
        if until == "translate":
            return None
        need_parse = bool(set(self.features) & (set(PARSE_FEATURES) | set(JUDGED_FEATURES)))
        for v in self.versions:
            if need_parse:
                self.parses(v)
            self.ngram_tokens(v)
        if until == "parse":
            return None
        identity = None
        if self.cfg.round_trip.identity_check:
            identity = self.identity_check()
            if not identity["pass"]:
                raise RuntimeError(f"identity check failed: {identity}")
        surprisal = self.surprisal_table() if "ngram_surprisal" in self.features else None
        for v in self.versions:
            for f in [f for f in self.features if f in JUDGED_FEATURES]:
                self.candidates(v, f)
        if until == "candidates":
            return None
        judgements = self.judgements(yes=yes)
        frames = []
        for v in self.versions:
            f = self.version_sentences(v)[SENT_KEYS + ["segment_kind"]].copy()
            f["n_sentences"] = 1
            if need_parse:
                pc = self.parse_counts(v) if set(self.features) & set(PARSE_FEATURES) else None
                if pc is not None:
                    f = f.merge(pc.drop(columns=["segment_kind", "n_sentences"],
                                        errors="ignore"), on=SENT_KEYS, how="left")
            if set(self.features) & set(NGRAM_FEATURES):
                f = f.merge(self.ngram_counts(v, surprisal), on=SENT_KEYS, how="left")
            if set(self.features) & set(JUDGED_FEATURES):
                f = f.merge(self.judged_counts(v, judgements), on=SENT_KEYS, how="left")
            f.insert(0, "version", v)
            frames.append(f)
        per_sentence = pd.concat(frames, ignore_index=True)
        for c in per_sentence.columns:
            if c.startswith(("n_", "k_", "dl_", "sum_")):
                per_sentence[c] = per_sentence[c].fillna(0)
        for (v, f), docs_missing in self._unanswered.items():
            if docs_missing and K_COL[f] in per_sentence:
                m = (per_sentence["version"] == v) & per_sentence["run_id"].isin(docs_missing)
                per_sentence.loc[m, K_COL[f]] = np.nan
        if not len(judgements) and set(self.features) & set(JUDGED_FEATURES):
            per_sentence = per_sentence.drop(columns=[c for c in K_COL.values()
                                                      if c in per_sentence], errors="ignore")
        loops = self.loop_sentences()
        loop_keys = set(map(tuple, loops[SENT_KEYS].to_numpy())) if len(loops) else set()
        per_sentence["in_loop"] = [k in loop_keys for k in
                                   map(tuple, per_sentence[SENT_KEYS].to_numpy())]
        per_sentence = per_sentence.rename(columns={"run_id": "doc_id"}).drop(columns="turn_idx")
        doc_table = self.doc_table()
        result = Result(per_sentence=per_sentence, documents=doc_table, config=self.cfg,
                        judged=len(judgements) > 0, out_dir=self.out)
        result.write()
        self._write_examples()
        self._write_manifest(result, identity, judgements, time.time() - t0, loops)
        from .detectors import lexicon as LX
        if LX.UNKNOWN_PAIRS:
            self.notes.append(
                f"{len(LX.UNKNOWN_PAIRS)} verb + preposition pairs were not in the included "
                "table and no built reference has verb + preposition counts to score them; "
                "they counted as not selected, so animate_verb_inanimate_subject candidates "
                "can differ slightly from the paper's procedure. Build the references "
                "(`ai-intelligibility build-reference --corpus ...`) to score them.")
        if self.cfg.plots and not self.cfg.compute.shard:   # shards: after `merge`
            self.notes.extend(draw_figures(self.out, self.log))
        self.log(f"done in {time.time() - t0:.0f}s: {self.out}")
        for n in self.notes:
            self.log("note: " + n)
        return result

    def _write_examples(self) -> None:
        ex = self.out / "examples"
        ex.mkdir(parents=True, exist_ok=True)
        for f in [f for f in self.features if f in JUDGED_FEATURES]:
            items = pd.concat([self.candidates(v, f) for v in self.versions], ignore_index=True)
            items.rename(columns={"run_id": "doc_id"}).drop(columns="turn_idx").to_csv(
                ex / f"{f}_candidates.csv", index=False)

    @staticmethod
    def _unknown_pairs() -> int:
        from .detectors import lexicon as LX
        return len(LX.UNKNOWN_PAIRS)

    def _write_manifest(self, result, identity, judgements, seconds, loops) -> None:
        import spacy
        cfg = self.cfg
        versions = {}
        for v in self.versions[1:]:
            from .roundtrip.translate import MODELS, model_revision
            from .roundtrip.versions import parse_version
            tr, pv = parse_version(v)
            versions[v] = {"model": MODELS[tr], "revision": model_revision(tr), "pivot": pv,
                           "saved": cfg.round_trip.use_saved}
        try:
            parser_version = spacy.load(cfg.compute.parser).meta.get("version") \
                if self._nlp is None else self._nlp.meta.get("version")
        except Exception:  # noqa: BLE001
            parser_version = None
        from .judge.base import FEATURE_PARTS, question_sha
        manifest = {
            "toolkit": "ai-intelligibility", "version": __version__, "created": _now(),
            "python": platform.python_version(), "spacy": spacy.__version__,
            "parser": {"name": cfg.compute.parser, "version": parser_version,
                       "comparable_to_paper": cfg.compute.parser == "en_core_web_trf"},
            "config": cfg.to_dict(),
            "documents": {"n": len(self.documents()), "sha256_16": self._doc_hash},
            "features": self.features,
            "versions": {"original": {}, **versions},
            "loop_sentences": int(len(loops[SENT_KEYS].drop_duplicates())) if len(loops) else 0,
            "identity_check": identity,
            "judge": {"provider": cfg.judge.provider, "use_saved": cfg.judge.use_saved,
                      "names": sorted(set(judgements["judge"])) if len(judgements) else [],
                      "question_sha": {f: question_sha(f) for f in FEATURE_PARTS}},
            "verb_prep_unknown_pairs": self._unknown_pairs(),
            "notes": self.notes, "timings_s": self.timings, "seconds": round(seconds, 1),
        }
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))


def run(cfg: Config, documents=None, yes: bool = False, until: str | None = None, log=print):
    """Run a configuration end to end and return a `Result` (or None with `until`)."""
    return Run(cfg, documents=documents, log=log).run(until=until, yes=yes)


def merge_shards(output_dir: str | Path, cfg: Config, log=print):
    """Combine `run --shard i/N` outputs into one result in `output_dir`."""
    from .result import Result
    out = Path(output_dir)
    shard_dirs = sorted((out / "shards").glob("shard-*-of-*"))
    if not shard_dirs:
        raise FileNotFoundError(f"no shards under {out / 'shards'}")
    n = {d.name.rsplit("-of-", 1)[1] for d in shard_dirs}
    if len(n) != 1 or len(shard_dirs) != int(n.pop()):
        raise ValueError(f"incomplete shard set in {out / 'shards'}: {[d.name for d in shard_dirs]}")
    ps = pd.concat([pd.read_parquet(d / "per_sentence.parquet") for d in shard_dirs],
                   ignore_index=True)
    docs = pd.concat([pd.read_parquet(d / "documents.parquet") for d in shard_dirs],
                     ignore_index=True)
    judged = any(c.startswith("k_") for c in ps.columns)
    res = Result(per_sentence=ps, documents=docs, config=cfg, judged=judged, out_dir=out)
    res.write()
    log(f"merged {len(shard_dirs)} shards into {out}")
    if cfg.plots:
        for n in draw_figures(out, log):
            log("note: " + n)
    return res


def draw_figures(out: Path, log) -> list[str]:
    """The run's figures (plots.py); a failure here never fails the run. Returns notes."""
    try:
        from .plots import plot_run
        plot_run(out, log=log)
        return []
    except Exception as e:                       # noqa: BLE001
        return [f"figures were not drawn ({type(e).__name__}: {e}); "
                f"`ai-intelligibility plot {out}` draws them"]
