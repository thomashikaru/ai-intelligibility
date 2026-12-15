"""Building a reference from a corpus: the count, index and (if KenLM is installed) lm
steps, the readers for the paper's corpora, and how runs find a built reference."""
import json
import os
import shutil

import numpy as np
import pandas as pd
import pytest

from ai_intelligibility import Config
from ai_intelligibility import resources as R
from ai_intelligibility.reference import corpora as C
from ai_intelligibility.reference.build import (BuildOptions, build_reference,
                                                kenlm_programs, token_lines)
from ai_intelligibility.reference.index import build_from_texts

DOCS = [
    ("a", "# Notes\n\nWe rely on the parser. They rely on it too.\n\n- a list item\n- another"),
    ("b", "I looked at the `load_config()` output. It fails on the load-bearing case."),
    ("c", "```\ncode is skipped\n```\n\nShe relied on him. We rely on them."),
]


def _build(tmp_path, docs=DOCS, **kw):
    opt = BuildOptions(workers=2, lm=False, **kw)
    return build_reference("toy", iter(docs), tmp_path, {"test": 1}, opt, log=lambda *a: None)


def test_index_matches_the_measured_texts_ngrams(tmp_path):
    rec = _build(tmp_path)
    built = np.load(tmp_path / "toy" / "attested_2gram.npy")
    direct = build_from_texts([t for _, t in DOCS], log=lambda *a: None).hashes
    assert np.array_equal(built, direct)
    # No bigram crosses a line, so each line of L tokens gives L - 1 bigrams.
    assert rec["n_bigram_tokens"] == rec["n_tokens"] - rec["n_lines"]
    assert rec["n_bigram_types"] == len(built)


def test_token_lines_break_at_boundaries():
    lines = list(token_lines("# Title\n\nFirst sentence here. Second one.\n\n- item"))
    assert lines == ["title", "first sentence here", "second one", "item"]
    # Code spans are dropped with a boundary; hyphens split.
    assert list(token_lines("Call `f()` then load-bearing walls.")) == \
        ["call", "then load bearing walls"]


def test_verb_prep_counts(tmp_path):
    _build(tmp_path)
    d = tmp_path / "toy"
    vp = pd.read_parquet(d / "verb_prep_counts.parquet").set_index(["form", "prep"])["count"]
    assert vp[("rely", "on")] == 3 and vp[("relied", "on")] == 1
    forms = pd.read_parquet(d / "form_counts.parquet").set_index("form")["count"]
    assert forms["rely"] == 3
    meta = json.loads((d / "verb_prep_counts.json").read_text())
    assert meta["n_any"] >= 4


def test_finished_steps_are_skipped(tmp_path):
    _build(tmp_path)
    before = (tmp_path / "toy" / "attested_2gram.npy").stat().st_mtime_ns

    def no_docs():
        raise AssertionError("the corpus was read again")
        yield
    build_reference("toy", no_docs(), tmp_path, {"test": 1}, BuildOptions(lm=False),
                    log=lambda *a: None)
    assert (tmp_path / "toy" / "attested_2gram.npy").stat().st_mtime_ns == before
    with pytest.raises(RuntimeError, match="different source"):
        build_reference("toy", iter(DOCS), tmp_path, {"test": 2}, BuildOptions(lm=False),
                        log=lambda *a: None)


def test_max_tokens_stops_early(tmp_path):
    docs = [(str(i), "One two three four. " * 50_000) for i in range(8)]
    rec = _build(tmp_path, docs=docs, max_tokens=100_000)
    assert rec["truncated"] and rec["n_tokens"] < 8 * 200_000


@pytest.mark.skipif(not (shutil.which("lmplz") or os.environ.get("AII_KENLM_BIN")),
                    reason="KenLM's lmplz is not installed")
def test_lm_step(tmp_path):
    pytest.importorskip("kenlm")
    kenlm_programs()
    docs = [(str(i), f"The model reads text number {i}. We rely on the parser here.")
            for i in range(300)]
    opt = BuildOptions(workers=2, lm_memory="1G")
    rec = build_reference("toy", iter(docs), tmp_path, {"test": 1}, opt, log=lambda *a: None)
    assert "lm" in rec["steps_done"] and (tmp_path / "toy" / "kenlm.binary").exists()
    from ai_intelligibility.ngrams import kenlm_surprisal
    s = kenlm_surprisal(tmp_path / "toy" / "kenlm.binary", ["rely on the", "rely the on"])
    assert s["rely on the"] < s["rely the on"]


def test_readers(tmp_path):
    md = C.html_to_markdown("<p>Use <code>df.head()</code> to look.</p><pre><code>x = 1\n"
                            "</code></pre><ul><li>one</li><li>two</li></ul>")
    assert "`df.head()`" in md and "```" in md and "- one" in md
    assert C.normalize_wikipedia("Etymology\nThe name  \n  comes from") == \
        "Etymology\n\nThe name\n\ncomes from"
    (tmp_path / "lines.txt").write_text("first line here\nsecond line\n")
    docs = list(C.iter_lines([tmp_path / "lines.txt"]))
    assert list(token_lines(docs[0][1])) == ["first line here", "second line"]
    pd.DataFrame({"body": ["Some text.", "More text."]}).to_csv(tmp_path / "t.csv")
    assert [t for _, t in C.iter_files([tmp_path / "t.csv"], "body")] == \
        ["Some text.", "More text."]


def test_paper_corpora_are_pinned():
    full = {c: C.selection(c, "paper") for c in C.CORPORA}
    reduced = {c: C.selection(c, "reduced") for c in C.CORPORA}
    assert len(full["wikipedia"].files()) == 41 and len(reduced["wikipedia"].files()) == 11
    assert len(full["stackexchange"].files()) == 23 and len(reduced["stackexchange"].files()) == 22
    assert (full["opensubtitles"].release, full["opensubtitles"].stride) == ("v2024", 1)
    assert reduced["opensubtitles"].download_bytes() == 3_663_376_519
    assert all(s.scale == "paper" for s in full.values())
    assert C.selection("opensubtitles", "reduced", stride=3).scale == "custom"
    assert C.selection("wikipedia", shards=tuple(range(41))).scale == "paper"
    with pytest.raises(ValueError):
        C.selection("stackexchange", sites=("nosuch.stackexchange.com",))


def test_runs_find_a_built_reference(tmp_path, monkeypatch):
    _build(tmp_path)
    cfg = Config.from_dict({"data": {"kind": "table", "path": "x.csv", "register": "chat"},
                            "features": ["unattested_bigrams"],
                            "resources": {"reference_dir": str(tmp_path),
                                          "references": {"chat": "toy"}}})
    R.set_reference_dir(cfg.resources.reference_dir)
    R.set_reference_map(cfg.resources.references)
    try:
        assert R.reference_index_path("toy") == tmp_path / "toy" / "attested_2gram.npy"
        assert R.reference_map()["chat"] == "toy"
        assert R.reference_map()["code"] == "stackexchange"
        assert R.verb_prep_count_dirs() == [tmp_path / "toy"]
        assert R.reference_index_path("nonexistent") is None
    finally:
        R.set_reference_dir(None)
        R.set_reference_map(None)
    with pytest.raises(Exception, match="registers"):
        Config.from_dict({"data": {"kind": "sample"},
                          "resources": {"references": {"chats": "toy"}}})
