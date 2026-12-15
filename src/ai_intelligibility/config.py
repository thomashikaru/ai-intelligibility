"""The run configuration: one object (or one YAML file) that says everything about a run.

    import ai_intelligibility as aii
    cfg = aii.Config.from_yaml("ai-intelligibility.yaml")
    cfg.to_yaml("copy.yaml")            # the same config, round-tripped

Unknown keys are errors, so a typo fails loudly instead of being ignored.

**Secrets never go in a config.** A key is named by the environment variable that holds
it (`judge.api_key_env`), and loading refuses any field called api_key, token, password
or secret, and any value that looks like a key.
"""
from __future__ import annotations

import re
import warnings
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Register = Literal["chat", "code", "essay", "general"]

ALL_FEATURES = ("dependency_length", "object_relatives", "noun_stacks", "unattested_bigrams",
                "ngram_surprisal", "denominal_verbs", "animate_verb_inanimate_subject")
# Features that need neither a judge nor a built reference (surprisal from GPT-2).
FREE_FEATURES = ("dependency_length", "object_relatives", "noun_stacks", "ngram_surprisal")
JUDGED_FEATURES = ("denominal_verbs", "animate_verb_inanimate_subject")

# Per register: the paper's reference corpus (n-grams, human part-of-speech profiles) and
# which segments the detectors scan. `resources.references` can point a register's
# n-gram measures at another reference.
REGISTER_TIER = {"chat": "opensubtitles", "code": "stackexchange", "essay": "wikipedia",
                 "general": "wikipedia"}
DETECTOR_SEGMENTS = {"chat": "all", "code": "all", "essay": "prose", "general": "prose"}

_SECRET_KEYS = re.compile(r"^(api[_-]?key|apikey|token|access[_-]?token|password|secret|"
                          r"client[_-]?secret|bearer)$", re.I)
_KEYLIKE = re.compile(r"^(?:sk|rk|pk|ts|tsk|ghp|gho|hf|xox[abp])[-_][A-Za-z0-9_\-]{12,}$"
                      r"|^[A-Za-z0-9_\-]{32,}$")


def _check_secrets(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            here = f"{path}.{k}" if path else str(k)
            if _SECRET_KEYS.match(str(k)):
                raise ValueError(
                    f"config field {here!r} looks like a secret. Keys never go in a config "
                    "file: put the key in an environment variable and name the variable "
                    "with `api_key_env` (e.g. judge.api_key_env: TYPESAFE_API_KEY).")
            _check_secrets(v, here)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_secrets(v, f"{path}[{i}]")
    elif isinstance(obj, str):
        s = obj.strip()
        if _KEYLIKE.match(s) and any(c.isdigit() for c in s) and any(c.isalpha() for c in s):
            raise ValueError(
                f"config value at {path!r} looks like an API key. Put keys in environment "
                "variables and name the variable with `api_key_env` instead.")


# `register` is a field name here, not BaseModel's ABC method; the shadowing is intended.
warnings.filterwarnings("ignore", message='Field name "register"', category=UserWarning)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataSpec(_Strict):
    """Where the documents are and how to read them."""
    kind: Literal["table", "text_dir", "chat_jsonl", "hf_dataset", "sample", "python"] = "table"
    path: str | None = None                    # file, glob or folder
    text_col: str = "text"
    id_col: str | None = None                  # default: row number
    group_cols: list[str] = Field(default_factory=list)
    register: Register | None = None           # one register for every document ...
    register_col: str | None = None            # ... or one per row
    cluster_col: str | None = None             # resampling unit (default: conversation or doc)
    strata_col: str | None = None              # resample within this (e.g. a prompt id)
    headings_col: str | None = None            # lines that are section headings
    mask_spans_col: str | None = None          # [[start, end], ...] masked character ranges
    # text_dir
    glob: str = "**/*"
    group_from_path: list[str] = Field(default_factory=list)
    # chat_jsonl
    messages_col: str = "messages"
    conversation_id_col: str | None = None
    role: str = "assistant"
    # hf_dataset
    dataset: str | None = None
    dataset_config: str | None = None
    split: str = "train"
    # sample
    sample_settings: list[Literal["chat", "code", "essay"]] = Field(
        default_factory=lambda: ["chat", "code", "essay"])

    @model_validator(mode="after")
    def _check(self):
        if self.kind in ("table", "text_dir", "chat_jsonl") and not self.path:
            raise ValueError(f"data.kind={self.kind!r} needs data.path")
        if self.kind == "hf_dataset" and not self.dataset:
            raise ValueError("data.kind='hf_dataset' needs data.dataset")
        if self.register is None and self.register_col is None and self.kind not in (
                "sample", "python"):
            raise ValueError("say which register the text is: data.register (chat, code, "
                             "essay or general) or data.register_col")
        return self


class NgramSurprisalOptions(_Strict):
    lm: Literal["kenlm", "gpt2", "table"] = "gpt2"
    lm_model: str = "gpt2"                     # any Hugging Face causal LM, for lm: gpt2
    table: str | None = None                   # lm: table, a parquet of gram -> bits


class UnattestedOptions(_Strict):
    reference: str = "auto"                    # auto = each register's reference
                                               # (resources.references); or one reference
                                               # name or folder for every register


class FeatureSpec(_Strict):
    id: str
    ngram_surprisal: NgramSurprisalOptions | None = None
    unattested_bigrams: UnattestedOptions | None = None


class Translation(_Strict):
    translator: Literal["nllb", "tgemma"] = "nllb"
    pivot: str = "jpn_Jpan"            # a FLORES-200 code; the paper used jpn_Jpan, rus_Cyrl

    @model_validator(mode="after")
    def _pivot(self):
        from .roundtrip.languages import check_pivot
        check_pivot(self.translator, self.pivot)
        return self

    @property
    def version(self) -> str:
        return f"rt:{self.translator}:{self.pivot}"


class RoundTrip(_Strict):
    enabled: bool = True
    translations: list[Translation] = Field(default_factory=lambda: [Translation()])
    drop_loops: bool = True                    # the paper's loop rule (all versions)
    identity_check: bool = True                # measure the original through the RT path
    saved: str | None = None                   # a parquet of saved back-translations
    use_saved: bool = False                    # take round trips from `saved` (or the sample)


class JudgeSpec(_Strict):
    provider: Literal["typesafe", "python", "none"] = "typesafe"
    model: str = "jev-1.13.0"
    api_key_env: str = "TYPESAFE_API_KEY"
    max_usd: float | None = None               # refuse to start above this projection
    concurrency: int = 4
    max_retries: int = 4
    questions: Literal["all", "primary"] = "all"
    callable: str | None = None                # provider: python, "file.py:function"
    name: str | None = None                    # provider: python, recorded with answers
    passes: dict[str, int] = Field(default_factory=lambda: {
        "denominal_verbs": 1, "animate_verb_inanimate_subject": 2})
    use_saved: bool = False                    # sample only: replay the paper's answers

    @field_validator("api_key_env")
    @classmethod
    def _env_name(cls, v: str) -> str:
        if not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", v):
            raise ValueError("judge.api_key_env is the NAME of an environment variable "
                             "(e.g. TYPESAFE_API_KEY), not the key itself")
        return v

    @model_validator(mode="after")
    def _check(self):
        if self.provider == "python" and not self.callable:
            raise ValueError("judge.provider='python' needs judge.callable "
                             "('path/to/file.py:function')")
        return self


class Compute(_Strict):
    device: Literal["auto", "cpu", "cuda", "mps"] = "auto"
    parser: str = "en_core_web_trf"
    batch_size: int = 64
    n_process: int = 1
    translate_batch_tokens: int | None = None
    shard: str | None = None                   # "i/N": process one slice of the documents

    @field_validator("shard")
    @classmethod
    def _shard(cls, v):
        if v is None:
            return v
        m = re.match(r"^(\d+)/(\d+)$", v)
        if not m or not (0 <= int(m.group(1)) < int(m.group(2))):
            raise ValueError("compute.shard is 'i/N' with 0 <= i < N, e.g. '0/4'")
        return v


class Resources(_Strict):
    reference_dir: str | None = None           # where build-reference puts references
                                               # (default <cache_dir>/reference)
    references: dict[str, str] = Field(default_factory=dict)
                                               # register -> reference name, e.g.
                                               # {chat: my_forum}; default: the paper's
    data_dir: str | None = None                # a copy of the paper's own files (optional)
    cache_dir: str | None = None
    lexicon_dir: str | None = None

    @field_validator("references")
    @classmethod
    def _registers(cls, v: dict[str, str]) -> dict[str, str]:
        bad = set(v) - set(REGISTER_TIER)
        if bad:
            raise ValueError(f"resources.references keys are registers "
                             f"({', '.join(REGISTER_TIER)}), not {sorted(bad)}")
        return v


class Config(_Strict):
    output_dir: str = "results"
    data: DataSpec = Field(default_factory=lambda: DataSpec(kind="sample"))
    features: list[str | FeatureSpec] | Literal["all", "free"] = "all"
    round_trip: RoundTrip = Field(default_factory=RoundTrip)
    judge: JudgeSpec = Field(default_factory=JudgeSpec)
    compute: Compute = Field(default_factory=Compute)
    resources: Resources = Field(default_factory=Resources)
    plots: bool = True                 # draw figures/ at the end of a run (plots.py)

    @model_validator(mode="before")
    @classmethod
    def _no_secrets(cls, data):
        if isinstance(data, dict):
            _check_secrets(data)
        return data

    @field_validator("features", mode="before")
    @classmethod
    def _features(cls, v):
        if isinstance(v, str):
            if v not in ("all", "free"):
                raise ValueError("features: 'all', 'free' or a list of feature ids")
            return v
        out = []
        for f in v:
            if isinstance(f, dict) and len(f) == 1 and "id" not in f:
                (fid, opts), = f.items()
                f = {"id": fid, fid: opts or {}}
            fid = f if isinstance(f, str) else (f.get("id") if isinstance(f, dict) else f.id)
            if fid not in ALL_FEATURES:
                raise ValueError(f"unknown feature {fid!r}; the features are "
                                 f"{', '.join(ALL_FEATURES)}")
            out.append(f)
        return out

    # -- derived -----------------------------------------------------------------------

    def feature_ids(self) -> list[str]:
        if self.features == "all":
            return list(ALL_FEATURES)
        if self.features == "free":
            return list(FREE_FEATURES)
        return [f if isinstance(f, str) else f.id for f in self.features]

    def feature_options(self, fid: str):
        default = {"ngram_surprisal": NgramSurprisalOptions(),
                   "unattested_bigrams": UnattestedOptions()}.get(fid)
        if isinstance(self.features, list):
            for f in self.features:
                if isinstance(f, FeatureSpec) and f.id == fid:
                    return getattr(f, fid, None) or default
        return default

    def versions(self) -> list[str]:
        out = ["original"]
        if self.round_trip.enabled:
            out += [t.version for t in self.round_trip.translations]
        return out

    # -- I/O ---------------------------------------------------------------------------

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        # A section left with only comments ("resources:") loads as None: use its defaults.
        raw = {k: v for k, v in raw.items() if v is not None}
        return cls.model_validate(raw)

    @classmethod
    def from_dict(cls, d: dict) -> "Config":
        return cls.model_validate(d)

    def to_dict(self) -> dict:
        return self.model_dump(mode="json", exclude_none=True)

    def to_yaml(self, path: str | Path | None = None) -> str:
        text = yaml.safe_dump(self.to_dict(), sort_keys=False)
        if path is not None:
            Path(path).write_text(text)
        return text
