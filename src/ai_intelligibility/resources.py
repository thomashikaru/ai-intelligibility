"""Where the toolkit's files live, and the commands that fetch the ones it does not include.

Three kinds of resource:

* **Package data** (`package_data`): small files that come inside the package, such as
  the judge's question files, the human part-of-speech profiles used for denominal-verb
  candidates, and the dependency-length standard weights.
* **Downloaded once into the cache** (`cache_dir`): WordNet 3.0 and VerbNet 3.3
  (`download_lexicons`) and the spaCy parser (`download_parser`). Hugging Face models
  (GPT-2, NLLB-200, TranslateGemma) go to the Hugging Face cache as usual.
* **References** (`reference_dir`): the files the n-gram measures read, built from a
  human corpus by `ai-intelligibility build-reference`, one folder per reference
  (default: `<cache>/reference/`). See docs/building_references.md.

Nothing here is downloaded implicitly: every fetch is a command the user runs.
"""
from __future__ import annotations

import os
import subprocess
import sys
from importlib import resources as _ir
from pathlib import Path

# Environment variables that override the defaults. Each is optional.
ENV_CACHE = "AII_CACHE_DIR"        # where lexicons and other downloads go
ENV_REFERENCES = "AII_REFERENCE_DIR"  # where build-reference writes and runs read
ENV_DATA = "AII_DATA_DIR"          # a copy of the paper's own files (reference/, lexicons/)
ENV_LEXICONS = "AII_LEXICON_DIR"   # an existing NLTK data folder with wordnet + verbnet

PINNED_WORDNET_VERSION = "3.0"
PINNED_VERBNET_VERSION = "3.3"
SPACY_MODEL = "en_core_web_trf"
SPACY_MODEL_VERSION = "3.8.0"

# The paper's choice of reference per register.
DEFAULT_REFERENCES = {"chat": "opensubtitles", "code": "stackexchange", "essay": "wikipedia",
                      "general": "wikipedia"}

_state: dict = {"cache": None, "data": None, "lexicons": None, "references": None,
                "reference_map": None}


def package_data(name: str) -> Path:
    """Path of a file included in `ai_intelligibility/data/`."""
    return Path(str(_ir.files("ai_intelligibility") / "data" / name))


def cache_dir() -> Path:
    """The toolkit's download cache (created on first use)."""
    if _state["cache"] is not None:
        return _state["cache"]
    env = os.environ.get(ENV_CACHE)
    if env:
        path = Path(env).expanduser()
    else:
        try:
            from platformdirs import user_cache_dir
            path = Path(user_cache_dir("ai-intelligibility"))
        except ImportError:  # pragma: no cover - platformdirs is a dependency
            path = Path.home() / ".cache" / "ai-intelligibility"
    return path


def set_cache_dir(path: str | Path | None) -> None:
    _state["cache"] = Path(path).expanduser() if path else None


def lexicon_dir() -> Path:
    if _state["lexicons"] is not None:
        return _state["lexicons"]
    env = os.environ.get(ENV_LEXICONS)
    return Path(env).expanduser() if env else cache_dir() / "lexicons"


def set_lexicon_dir(path: str | Path | None) -> None:
    _state["lexicons"] = Path(path).expanduser() if path else None


def data_dir() -> Path | None:
    """A folder with the paper's own files, if one is configured (optional)."""
    if _state["data"] is not None:
        return _state["data"]
    env = os.environ.get(ENV_DATA)
    return Path(env).expanduser() if env else None


def set_data_dir(path: str | Path | None) -> None:
    _state["data"] = Path(path).expanduser() if path else None


def reference_dir() -> Path:
    """Where references live: `resources.reference_dir`, $AII_REFERENCE_DIR, the
    `reference/` folder of a configured data_dir, or `<cache>/reference`."""
    if _state["references"] is not None:
        return _state["references"]
    env = os.environ.get(ENV_REFERENCES)
    if env:
        return Path(env).expanduser()
    d = data_dir()
    if d is not None and (d / "reference").is_dir():
        return d / "reference"
    return cache_dir() / "reference"


def set_reference_dir(path: str | Path | None) -> None:
    _state["references"] = Path(path).expanduser() if path else None


def reference_map() -> dict[str, str]:
    """register -> reference name (the paper's choice unless the config changes it)."""
    return {**DEFAULT_REFERENCES, **(_state["reference_map"] or {})}


def set_reference_map(mapping: dict[str, str] | None) -> None:
    _state["reference_map"] = dict(mapping) if mapping else None


# --------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------

def lexicons_ok() -> bool:
    d = lexicon_dir()
    return (d / "corpora").exists() and any((d / "corpora").glob("wordnet*")) \
        and any((d / "corpora").glob("verbnet*"))


def download_lexicons(log=print) -> Path:
    """WordNet 3.0 + VerbNet 3.3 (+ OMW 1.4, which NLTK's WordNet reader imports) into
    the lexicon directory, then check that they load and are the pinned versions."""
    import nltk

    dest = lexicon_dir()
    dest.mkdir(parents=True, exist_ok=True)
    failures: list[str] = []
    for corpus in ("wordnet", "verbnet", "omw-1.4"):
        try:
            nltk.download(corpus, download_dir=str(dest), quiet=True)
        except Exception as exc:  # noqa: BLE001 - every failure is reported
            failures.append(f"{corpus}: {exc!r}")
    if str(dest) not in nltk.data.path:
        nltk.data.path.insert(0, str(dest))
    try:
        from nltk.corpus import verbnet as vn
        from nltk.corpus import wordnet as wn
        if wn.get_version() != PINNED_WORDNET_VERSION:
            failures.append(f"wordnet version {wn.get_version()} != {PINNED_WORDNET_VERSION}")
        if "swat-18.2" not in vn.classids(lemma="bite"):
            failures.append("verbnet: 'bite' not in swat-18.2; not VerbNet 3.3?")
    except Exception as exc:  # noqa: BLE001
        failures.append(f"load: {exc!r}")
    if failures:
        raise RuntimeError("lexicon download incomplete: " + "; ".join(failures))
    (dest / "PROVENANCE.txt").write_text(
        f"wordnet={PINNED_WORDNET_VERSION}\nverbnet={PINNED_VERBNET_VERSION}\n"
        f"nltk={nltk.__version__}\n")
    log(f"lexicons ready in {dest}")
    return dest


def parser_installed(model: str = SPACY_MODEL) -> bool:
    try:
        import spacy.util
        return spacy.util.is_package(model)
    except Exception:  # noqa: BLE001
        return False


def download_parser(model: str = SPACY_MODEL, log=print) -> None:
    """Install the pinned spaCy pipeline wheel (and spacy-transformers for trf)."""
    if model == SPACY_MODEL:
        url = ("https://github.com/explosion/spacy-models/releases/download/"
               f"{model}-{SPACY_MODEL_VERSION}/{model}-{SPACY_MODEL_VERSION}-py3-none-any.whl")
        pkgs = ["spacy-transformers>=1.3,<1.4", url]
    else:
        pkgs = [model]
    if parser_installed(model):
        log(f"{model} is already installed (uv sync installs it); nothing to do")
        return
    # uv environments have no pip: use the uv executable when there is one.
    import importlib.util
    import shutil
    if importlib.util.find_spec("pip") is not None:
        cmd = [sys.executable, "-m", "pip", "install", *pkgs]
    elif shutil.which("uv"):
        cmd = [shutil.which("uv"), "pip", "install", "--python", sys.executable, *pkgs]
    else:
        raise RuntimeError("neither pip nor uv is available to install the parser; "
                           "install one, or run: pip install " + " ".join(pkgs))
    log("running: " + " ".join(cmd))
    subprocess.run(cmd, check=True)


# --------------------------------------------------------------------------------------
# References
# --------------------------------------------------------------------------------------

def _reference_file(name: str, filename: str) -> Path | None:
    """`filename` of the reference `name` (a name under reference_dir, or a folder)."""
    for folder in (Path(name).expanduser(), reference_dir() / name,
                   cache_dir() / "reference" / name):
        if folder.is_dir() and (folder / filename).exists():
            return folder / filename
    return None


def reference_index_path(name: str, order: int = 2) -> Path | None:
    """The attestation index of a reference, or None if it has not been built."""
    p = Path(name).expanduser()
    if p.suffix == ".npy" and p.exists():
        return p
    return _reference_file(name, f"attested_{order}gram.npy")


def custom_reference_path(name: str, order: int = 2) -> Path:
    """Where `build-reference` writes a reference's attestation index."""
    return reference_dir() / name / f"attested_{order}gram.npy"


def kenlm_path(name: str) -> Path | None:
    return _reference_file(name, "kenlm.binary") or _reference_file(name, f"{name}.binary")


def verb_prep_count_dirs() -> list[Path]:
    """Folders holding verb + preposition counts, one per reference in use. A data_dir
    in the paper's layout keeps them, summed over its three corpora, in `lexicons/`."""
    out = []
    for name in dict.fromkeys(reference_map().values()):
        p = _reference_file(name, "verb_prep_counts.parquet")
        if p is not None:
            out.append(p.parent)
    d = data_dir()
    if not out and d is not None and (d / "lexicons" / "verb_prep_counts.parquet").exists():
        out.append(d / "lexicons")
    return out


def describe_references() -> list[str]:
    """One line per reference found, for `doctor`."""
    lines = []
    root = reference_dir()
    names = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.is_dir() else []
    for name in names:
        have = [label for label, f in (("bigram index", "attested_2gram.npy"),
                                       ("KenLM model", "kenlm.binary"),
                                       ("verb + preposition counts",
                                        "verb_prep_counts.parquet"))
                if (root / name / f).exists()]
        lines.append(f"{name}: {', '.join(have) if have else 'incomplete build'}")
    return lines
