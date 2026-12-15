"""Attestation indexes: "does this n-gram occur anywhere in the reference corpus?"

The paper's unattested-pairs measure needs one bit per bigram: attested in the
register-matched reference corpus, or not. The full count tables behind the paper are
tens of gigabytes, so the toolkit stores, per reference tier, only the **set** of attested
n-gram types: each type's 64-bit BLAKE2b hash, sorted, in a NumPy `.npy` file that is
memory-mapped and searched with `np.searchsorted`.

A false positive (an unattested n-gram whose hash collides with an attested one) has
probability about N / 2**64 per query, for N attested types: about 1e-11 for the
182 million bigram types of English Wikipedia. There are no false negatives.

The n-gram strings are the tokenizer's match forms joined by single spaces, exactly as
`ngrams.build_ngram_tokens` writes them. A reference built from other text must go
through the same tokenizer (`build_from_texts`), or the forms will not match.
"""
from __future__ import annotations

import hashlib
import io
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np

HASH_BYTES = 8


def gram_hash(gram: str) -> int:
    """The stable 64-bit hash of one n-gram string (little-endian BLAKE2b-64)."""
    return int.from_bytes(hashlib.blake2b(gram.encode("utf-8"), digest_size=HASH_BYTES)
                          .digest(), "little")


def hash_array(grams: Iterable[str]) -> np.ndarray:
    return np.fromiter((gram_hash(g) for g in grams), dtype=np.uint64)


class AttestationIndex:
    """A sorted array of attested n-gram hashes. `in` and `attested()` look grams up."""

    def __init__(self, hashes: np.ndarray, name: str = "", order: int = 2):
        if hashes.dtype != np.uint64:
            raise TypeError("an attestation index is a uint64 array")
        self.hashes = hashes
        self.name = name
        self.order = order

    # -- construction ------------------------------------------------------------------

    @classmethod
    def load(cls, path: str | Path, name: str = "", order: int = 2) -> "AttestationIndex":
        arr = np.load(str(path), mmap_mode="r")
        return cls(arr, name=name or Path(path).parent.name, order=order)

    @classmethod
    def from_grams(cls, grams: Iterable[str], name: str = "", order: int = 2
                   ) -> "AttestationIndex":
        return cls(np.unique(hash_array(grams)), name=name, order=order)

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npy")
        np.save(str(tmp), np.asarray(self.hashes, dtype=np.uint64))
        tmp.rename(path)
        return path

    # -- lookup ------------------------------------------------------------------------

    def __len__(self) -> int:
        return int(self.hashes.shape[0])

    def attested(self, grams: list[str]) -> np.ndarray:
        """Boolean array: is each gram in the reference?"""
        if not len(grams):
            return np.zeros(0, dtype=bool)
        h = hash_array(grams)
        pos = np.searchsorted(self.hashes, h)
        pos = np.minimum(pos, max(len(self) - 1, 0))
        return (self.hashes[pos] == h) if len(self) else np.zeros(len(h), dtype=bool)

    def __contains__(self, gram: str) -> bool:
        return bool(self.attested([gram])[0])


# --------------------------------------------------------------------------------------
# Building
# --------------------------------------------------------------------------------------

def _chunks(it: Iterator[str], size: int = 5_000_000) -> Iterator[list[str]]:
    buf: list[str] = []
    for x in it:
        buf.append(x)
        if len(buf) >= size:
            yield buf
            buf = []
    if buf:
        yield buf


def build_from_grams(grams: Iterable[str], name: str = "", order: int = 2,
                     log=print) -> AttestationIndex:
    """Index any stream of n-gram strings, in bounded memory per chunk."""
    parts = []
    n = 0
    for chunk in _chunks(iter(grams)):
        parts.append(np.unique(hash_array(chunk)))
        n += len(chunk)
        log(f"  hashed {n:,} grams")
    hashes = np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.uint64)
    return AttestationIndex(hashes, name=name, order=order)


def iter_count_table(path: str | Path) -> Iterator[str]:
    """The gram column of a `count<TAB>gram` table, optionally zstd-compressed (the
    format the paper's reference count tables use)."""
    path = Path(path)
    if path.suffix == ".zst":
        proc = subprocess.Popen(["zstd", "-dcq", str(path)], stdout=subprocess.PIPE)
        assert proc.stdout is not None
        stream = io.TextIOWrapper(proc.stdout, encoding="utf-8")
    else:
        proc = None
        stream = open(path, encoding="utf-8")
    try:
        for line in stream:
            tab = line.find("\t")
            if tab >= 0:
                yield line[tab + 1:].rstrip("\n")
    finally:
        stream.close()
        if proc is not None:
            proc.wait()
            if proc.returncode not in (0, None):
                raise RuntimeError(f"zstd exited {proc.returncode} on {path}")


def build_from_count_table(path: str | Path, name: str = "", order: int = 2,
                           log=print) -> AttestationIndex:
    return build_from_grams(iter_count_table(path), name=name, order=order, log=log)


def build_from_texts(texts: Iterable[str], name: str = "custom", order: int = 2,
                     log=print) -> AttestationIndex:
    """Index the n-grams of raw documents (markdown or plain text), tokenized exactly as
    the measured text is, so that the two match form for form."""
    from ..ngrams import document_grams

    def grams() -> Iterator[str]:
        for t in texts:
            yield from document_grams(t, order)
    return build_from_grams(grams(), name=name, order=order, log=log)
