"""Build a reference from a human corpus: the files the n-gram measures read.

    ai-intelligibility build-reference --corpus wikipedia          # one of the paper's
    ai-intelligibility build-reference --name my_ref --input DIR   # your own corpus

A reference is a folder `<reference_dir>/<name>/`:

    tokens.txt.zst            the corpus tokenized: one run of tokens per line, where a
                              line ends at every sentence end and every boundary (a
                              heading, a list item, a dropped code span), so no n-gram
                              in any later step can cross one
    attested_2gram.npy        every bigram type that occurs (unattested_bigrams)
    kenlm.binary              a KenLM trigram model (ngram_surprisal with lm: kenlm)
    verb_prep_counts.parquet  "<pronoun> <verb form> <preposition>" trigram counts, and
    form_counts.parquet       "<pronoun> <verb form> *" counts, behind the verb +
    verb_prep_counts.json     preposition filter of the animate-verb measure
    build.json                what was built, from what, with which settings

Steps:

1. **count**: one parallel pass over the corpus. Each worker tokenizes a batch of
   documents with the toolkit's tokenizer (the same function that tokenizes the measured
   text) and returns the token lines, the hashes of the batch's bigram types and its
   pronoun-trigram counts. The parent writes the lines to `tokens.txt.zst` and spills the
   hashes to 16 bucket files by their top 4 bits, so the final de-duplication needs
   memory for one bucket at a time.
2. **index**: each bucket is sorted and de-duplicated; the buckets, in order, are the
   sorted index.
3. **lm**: KenLM's `lmplz` (modified Kneser-Ney, order 3 as in the paper) trains on
   `tokens.txt.zst`, and `build_binary` turns the result into `kenlm.binary`. This
   step needs the KenLM command-line programs (see docs/building_references.md) and is
   skipped with `--no-lm`.

Each finished step is recorded in `build.json`; running the command again skips it
(`--force` redoes everything).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

N_BUCKETS = 16
BATCH_CHARS = 2_000_000
LM_ORDER = 3

# Closed-class English prepositions, for the verb + preposition counts. The paper's
# counts also included the few other words its parses labelled as prepositions; the
# toolkit's own table already covers every pair in the paper's corpus.
PREPOSITIONS = frozenset("""aboard about above across after against along alongside amid
among around as at atop before behind below beneath beside besides between beyond but
by concerning despite down during except for from in including inside into like minus
near of off on onto opposite out outside over past per plus regarding round save since
than through throughout till to toward towards under underneath unlike until up upon
versus via with within without""".split())


@dataclass
class BuildOptions:
    workers: int = max(1, (os.cpu_count() or 2) - 1)
    lm: bool = True
    order: int = LM_ORDER
    lm_memory: str = "50%"            # lmplz -S: share of RAM (or e.g. 40G) for sorting
    kenlm_bin: str | None = None      # folder holding lmplz and build_binary
    tmp_dir: str | None = None        # lmplz -T: its temporary files
    max_tokens: int | None = None     # stop after this many tokens (a quick trial build)
    keep_tokens: bool = True          # keep tokens.txt.zst after the LM is built
    force: bool = False
    steps: tuple[str, ...] = ("count", "index", "lm")


@dataclass
class BuildRecord:
    name: str
    source: dict
    toolkit_version: str = ""
    started: str = ""
    steps_done: list[str] = field(default_factory=list)
    n_documents: int = 0
    n_lines: int = 0
    n_tokens: int = 0
    n_bigram_tokens: int = 0
    n_bigram_types: int = 0
    truncated: bool = False
    verb_prep: dict = field(default_factory=dict)
    lm: dict = field(default_factory=dict)
    seconds: dict = field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Worker
# --------------------------------------------------------------------------------------

def token_lines(md_text: str) -> Iterator[str]:
    """Markdown -> lines of match forms, a new line at every boundary, so that neither
    KenLM nor the counts can see an n-gram that crosses one."""
    from ..text.tokenize import tokenize_document

    for sentence in tokenize_document(md_text):
        run: list[str] = []
        for tok in sentence.tokens:
            if tok.boundary_before and run:
                yield " ".join(run)
                run = []
            run.append(tok.token)
        if run:
            yield " ".join(run)


def _hash(gram: str) -> int:
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest(),
                          "little")


def _work(batch: list[tuple[str, str]]):
    from ..detectors.lexicon import PRONOUN_SUBJECTS

    lines: list[str] = []
    hashes: set[int] = set()
    form_total: Counter = Counter()
    form_prep: Counter = Counter()
    n_any = n_tokens = n_bi = 0
    for doc in batch:
        text = doc[1]
        if len(doc) > 2 and doc[2] == "html":
            from .corpora import html_to_markdown
            text = html_to_markdown(text)
        for line in token_lines(text):
            lines.append(line)
            toks = line.split(" ")
            n_tokens += len(toks)
            n_bi += max(0, len(toks) - 1)
            for a, b in zip(toks, toks[1:]):
                hashes.add(_hash(a + " " + b))
            for i in range(len(toks) - 2):
                if toks[i] in PRONOUN_SUBJECTS:
                    n_any += 1
                    form_total[toks[i + 1]] += 1
                    if toks[i + 2] in PREPOSITIONS:
                        form_prep[(toks[i + 1], toks[i + 2])] += 1
    text = ("\n".join(lines) + "\n") if lines else ""
    return (text.encode("utf-8"), len(lines), n_tokens, n_bi,
            np.fromiter(hashes, dtype=np.uint64, count=len(hashes)),
            form_total, form_prep, n_any, len(batch))


def _batches(docs: Iterable[tuple], chars: int = BATCH_CHARS) -> Iterator[list[tuple]]:
    """Documents in batches of about `chars` characters. A document is `(doc_id, text)`
    or `(doc_id, html, "html")`."""
    batch, size = [], 0
    for doc in docs:
        batch.append(doc)
        size += len(doc[1])
        if size >= chars:
            yield batch
            batch, size = [], 0
    if batch:
        yield batch


def _ordered(ex, batches: Iterator, in_flight: int) -> Iterator:
    """Results of `_work` over `batches`, in order, with at most `in_flight` batches
    submitted at a time (`Executor.map` would read the whole corpus into memory first)."""
    from collections import deque

    pending: deque = deque()
    for batch in batches:
        pending.append(ex.submit(_work, batch))
        if len(pending) >= in_flight:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


# --------------------------------------------------------------------------------------
# Steps
# --------------------------------------------------------------------------------------

class _TokenWriter:
    """Writes tokens.txt.zst through the zstd program, or plain tokens.txt without it."""

    def __init__(self, folder: Path):
        self.zstd = shutil.which("zstd")
        self.path = folder / ("tokens.txt.zst" if self.zstd else "tokens.txt")
        self.tmp = self.path.with_name(self.path.name + ".part")
        if self.zstd:
            self.fh = open(self.tmp, "wb")
            self.proc = subprocess.Popen([self.zstd, "-q", "-3", "-T0", "-c"],
                                         stdin=subprocess.PIPE, stdout=self.fh)
            self.out = self.proc.stdin
        else:
            self.proc = None
            self.out = self.fh = open(self.tmp, "wb")

    def write(self, data: bytes) -> None:
        self.out.write(data)

    def close(self) -> Path:
        if self.proc is not None:
            self.out.close()
            if self.proc.wait() != 0:
                raise RuntimeError("zstd failed while writing the token file")
        self.fh.close()
        self.tmp.rename(self.path)
        return self.path


def _count(docs: Iterable[tuple[str, str]], folder: Path, rec: BuildRecord,
           opt: BuildOptions, log) -> None:
    buckets = folder / "buckets"
    if buckets.exists():
        shutil.rmtree(buckets)
    buckets.mkdir(parents=True)
    bucket_fh = [open(buckets / f"{b:02d}.bin", "wb") for b in range(N_BUCKETS)]
    writer = _TokenWriter(folder)
    form_total: Counter = Counter()
    form_prep: Counter = Counter()
    n_any = 0
    t0 = last = time.time()
    try:
        with ProcessPoolExecutor(max_workers=opt.workers) as ex:
            for (text, n_lines, n_tok, n_bi, h, ft, fp, na, n_docs) in _ordered(
                    ex, _batches(docs), 2 * opt.workers):
                writer.write(text)
                rec.n_lines += n_lines
                rec.n_tokens += n_tok
                rec.n_bigram_tokens += n_bi
                rec.n_documents += n_docs
                top = (h >> np.uint64(60)).astype(np.int64)
                for b in np.unique(top):
                    h[top == b].tofile(bucket_fh[b])
                form_total.update(ft)
                form_prep.update(fp)
                n_any += na
                if time.time() - last > 60:
                    rate = rec.n_tokens / (time.time() - t0)
                    log(f"  {rec.n_tokens / 1e6:,.0f} million tokens "
                        f"({rate / 1e3:,.0f} thousand per second)")
                    last = time.time()
                if opt.max_tokens and rec.n_tokens >= opt.max_tokens:
                    rec.truncated = True
                    log(f"  stopping at {rec.n_tokens:,} tokens (--max-tokens)")
                    ex.shutdown(wait=False, cancel_futures=True)
                    break
    finally:
        for fh in bucket_fh:
            fh.close()
    writer.close()
    rec.seconds["count"] = round(time.time() - t0)

    import pandas as pd
    pd.DataFrame({"form": [k[0] for k in form_prep], "prep": [k[1] for k in form_prep],
                  "count": np.fromiter(form_prep.values(), dtype=np.int64,
                                       count=len(form_prep))}
                 ).to_parquet(folder / "verb_prep_counts.parquet", index=False)
    pd.DataFrame({"form": list(form_total),
                  "count": np.fromiter(form_total.values(), dtype=np.int64,
                                       count=len(form_total))}
                 ).to_parquet(folder / "form_counts.parquet", index=False)
    from ..detectors.lexicon import PRONOUN_SUBJECTS
    rec.verb_prep = {"n_any": n_any, "pronoun_subjects": sorted(PRONOUN_SUBJECTS),
                     "n_forms": len(form_total), "n_form_prep": len(form_prep)}
    (folder / "verb_prep_counts.json").write_text(json.dumps(rec.verb_prep, indent=1))
    log(f"  {rec.n_tokens:,} tokens in {rec.n_lines:,} lines from {rec.n_documents:,} "
        f"documents ({rec.seconds['count'] / 60:.0f} min)")


def _index(folder: Path, rec: BuildRecord, log) -> None:
    t0 = time.time()
    buckets = folder / "buckets"
    parts = []
    for b in range(N_BUCKETS):
        arr = np.fromfile(buckets / f"{b:02d}.bin", dtype=np.uint64)
        parts.append(np.unique(arr))
        del arr
    hashes = np.concatenate(parts) if parts else np.zeros(0, dtype=np.uint64)
    from .index import AttestationIndex
    AttestationIndex(hashes, name=rec.name).save(folder / "attested_2gram.npy")
    rec.n_bigram_types = int(len(hashes))
    shutil.rmtree(buckets)
    rec.seconds["index"] = round(time.time() - t0)
    log(f"  {rec.n_bigram_types:,} bigram types in attested_2gram.npy")


def kenlm_programs(folder: str | None = None) -> tuple[str, str]:
    """Paths of `lmplz` and `build_binary`: from `folder`, $AII_KENLM_BIN, or the PATH."""
    roots = [folder or os.environ.get("AII_KENLM_BIN")]
    found = []
    for prog in ("lmplz", "build_binary"):
        path = next((str(Path(r) / prog) for r in roots if r and (Path(r) / prog).exists()),
                    None) or shutil.which(prog)
        if not path:
            raise RuntimeError(
                f"KenLM's `{prog}` program was not found. Build KenLM (see "
                "docs/building_references.md) and pass --kenlm-bin <its build/bin folder> "
                "or set AII_KENLM_BIN; or skip the language model with --no-lm.")
        found.append(path)
    return found[0], found[1]


def _lm(folder: Path, rec: BuildRecord, opt: BuildOptions, log) -> None:
    lmplz, build_binary = kenlm_programs(opt.kenlm_bin)
    tokens = folder / "tokens.txt.zst"
    if not tokens.exists():
        tokens = folder / "tokens.txt"
    if not tokens.exists():
        raise FileNotFoundError(f"{folder} has no token file: run the count step first")
    tmp = Path(opt.tmp_dir) if opt.tmp_dir else folder / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    arpa = tmp / "model.arpa"
    t0 = time.time()
    cat = f'zstd -dcq "{tokens}"' if tokens.suffix == ".zst" else f'cat "{tokens}"'
    base = f'{cat} | "{lmplz}" -o {opt.order} -S {opt.lm_memory} -T "{tmp}"'
    fallback = False
    log(f"  training a {opt.order}-gram KenLM model (lmplz)")
    if subprocess.run(f'set -o pipefail; {base} > "{arpa}"', shell=True,
                      executable="/bin/bash").returncode != 0:
        # lmplz cannot estimate its discounts when some count of counts is zero, which
        # happens on small corpora; --discount_fallback is its documented remedy.
        log("  lmplz failed; retrying with --discount_fallback (normal for a small corpus)")
        fallback = True
        subprocess.run(f'set -o pipefail; {base} --discount_fallback > "{arpa}"',
                       shell=True, executable="/bin/bash", check=True)
    binary_tmp = folder / "kenlm.binary.part"
    subprocess.run([build_binary, "trie", str(arpa), str(binary_tmp)], check=True,
                   stdout=subprocess.DEVNULL)
    binary_tmp.rename(folder / "kenlm.binary")
    arpa.unlink(missing_ok=True)
    if not opt.tmp_dir:
        shutil.rmtree(tmp, ignore_errors=True)
    rec.lm = {"order": opt.order, "smoothing": "modified Kneser-Ney (lmplz)",
              "discount_fallback": fallback,
              "binary_bytes": (folder / "kenlm.binary").stat().st_size}
    rec.seconds["lm"] = round(time.time() - t0)
    log(f"  kenlm.binary: {rec.lm['binary_bytes'] / 1e9:.2f} GB "
        f"({rec.seconds['lm'] / 60:.0f} min)")


# --------------------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------------------

def build_reference(name: str, docs: Iterable[tuple[str, str]] | None, root: Path,
                    source: dict, opt: BuildOptions | None = None, log=print) -> dict:
    """Build (or finish building) the reference `root/name`. `docs` yields
    `(doc_id, markdown)`; it is only read if the count step still has to run."""
    from .. import __version__

    opt = opt or BuildOptions()
    folder = Path(root) / name
    folder.mkdir(parents=True, exist_ok=True)
    rec_path = folder / "build.json"
    rec = BuildRecord(name=name, source=source)
    if rec_path.exists() and not opt.force:
        old = json.loads(rec_path.read_text())
        rec = BuildRecord(**{k: v for k, v in old.items() if k in BuildRecord.__dataclass_fields__})
        if old.get("source") != source and "count" in rec.steps_done:
            raise RuntimeError(f"{folder} was built from a different source; pass --force "
                               "to rebuild it, or choose another --name")
    rec.toolkit_version = __version__
    rec.started = rec.started or datetime.now(timezone.utc).isoformat(timespec="seconds")
    if opt.force:
        rec.steps_done = []

    def save():
        rec_path.write_text(json.dumps(asdict(rec), indent=1))

    if "count" in opt.steps and "count" not in rec.steps_done:
        if docs is None:
            raise RuntimeError("the count step needs the corpus")
        log(f"[{name}] count: tokenizing with {opt.workers} workers")
        _count(docs, folder, rec, opt, log)
        rec.steps_done = ["count"]
        save()
    if "index" in opt.steps and "index" not in rec.steps_done:
        log(f"[{name}] index")
        _index(folder, rec, log)
        rec.steps_done.append("index")
        save()
    if opt.lm and "lm" in opt.steps and "lm" not in rec.steps_done:
        log(f"[{name}] lm")
        _lm(folder, rec, opt, log)
        rec.steps_done.append("lm")
        save()
        if not opt.keep_tokens:
            for f in ("tokens.txt.zst", "tokens.txt"):
                (folder / f).unlink(missing_ok=True)
    save()
    return asdict(rec)


def compare_with_paper(rec: dict, known: dict) -> list[str]:
    """How a rebuild compares with the paper's build of the same selection."""
    out = []
    for key, label in (("n_tokens", "tokens"), ("n_lines", "lines"),
                       ("n_bigram_tokens", "bigram tokens"),
                       ("n_bigram_types", "bigram types")):
        mine, paper = rec.get(key), known.get(key)
        if mine and paper:
            out.append(f"  {label:<14} {mine:>15,}   paper {paper:>15,}   "
                       f"({100 * (mine - paper) / paper:+.2f}%)")
    return out
