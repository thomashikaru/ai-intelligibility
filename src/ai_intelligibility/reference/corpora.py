"""Reference corpora: where the paper's three come from, and how any corpus is read.

A reference corpus is human-written text in the register of the text being measured.
The paper used three:

| name            | register      | source                                                    |
|-----------------|---------------|-----------------------------------------------------------|
| `wikipedia`     | essay/general | English Wikipedia, Hugging Face `wikimedia/wikipedia` `20231101.en` |
| `stackexchange` | code          | technical Stack Exchange sites and Stack Overflow, archive.org dump of April 2024 |
| `opensubtitles` | chat          | OpenSubtitles (OPUS), English monolingual file            |

The paper built each at two scales. The **paper** scale is the one its results use: all
41 Wikipedia files, 22 Stack Exchange sites plus Stack Overflow, and every line of
OpenSubtitles v2024 (about 14 billion tokens in all). The **reduced** scale, which the
paper used to validate the pipeline, is about a fifth of that: every 4th Wikipedia file,
the 22 sites without Stack Overflow, and every 2nd line of OpenSubtitles v2018.

`selection()` gives the exact files and sampling of either, so `build-reference
--corpus <name> [--scale reduced]` downloads the same files. Every reader yields
`(doc_id, markdown)` pairs; the build tokenizes them with the toolkit's own tokenizer, so
a reference n-gram and an n-gram of the measured text are the same string. Your own
corpus goes through `iter_files` instead.
"""
from __future__ import annotations

import gzip
import html as _html
import re
import shutil
import subprocess
import urllib.request
from collections.abc import Iterator
from dataclasses import dataclass, replace
from html.parser import HTMLParser
from pathlib import Path

WIKIPEDIA_URL = ("https://huggingface.co/datasets/wikimedia/wikipedia/resolve/"
                 "b04c8d1ceb2f5cd4588862100d08de323dccfbaa/20231101.en/{file}")
WIKIPEDIA_N_SHARDS = 41
WIKIPEDIA_SHARD_SIZES = (
    420296449, 351448367, 329024669, 330779424, 306945391, 243974056, 266288728,
    228195804, 247687191, 227378231, 233604795, 231748583, 239222511, 241146961,
    222798405, 234578705, 503153575, 230813705, 231055386, 195276969, 225141733,
    216445587, 201995404, 212615391, 220729597, 221292721, 208188233, 213980716,
    188376392, 217775627, 203945186, 215470925, 214242576, 202706223, 219010799,
    224459876, 610276598, 674143674, 538231796, 464851854, 421630218)


def wikipedia_file(i: int) -> str:
    return f"train-{i:05d}-of-{WIKIPEDIA_N_SHARDS:05d}.parquet"


STACKEXCHANGE_URL = "https://archive.org/download/stackexchange/{site}.7z"
# Archive sizes in bytes (the April 2024 dump), checked on download.
STACKEXCHANGE_SIZES = {
    "stats.stackexchange.com": 596_572_001,
    "softwareengineering.stackexchange.com": 363_040_159,
    "unix.stackexchange.com": 705_946_631,
    "serverfault.com": 859_606_467,
    "askubuntu.com": 1_071_610_861,
    "codereview.stackexchange.com": 508_596_604,
    "dba.stackexchange.com": 319_345_462,
    "datascience.stackexchange.com": 89_531_447,
    "security.stackexchange.com": 260_037_012,
    "cs.stackexchange.com": 130_990_559,
    "ai.stackexchange.com": 37_062_342,
    "scicomp.stackexchange.com": 37_462_189,
    "cstheory.stackexchange.com": 44_836_938,
    "networkengineering.stackexchange.com": 49_696_339,
    "devops.stackexchange.com": 16_771_120,
    "crypto.stackexchange.com": 104_069_150,
    "raspberrypi.stackexchange.com": 104_465_642,
    "emacs.stackexchange.com": 61_053_450,
    "bioinformatics.stackexchange.com": 17_525_174,
    "sqa.stackexchange.com": 39_356_564,
    "opensource.stackexchange.com": 17_706_206,
    "vi.stackexchange.com": 36_803_953,
    # Stack Overflow's dump comes in parts; this is its questions and answers.
    "stackoverflow.com-Posts": 23_026_928_274,
}
STACKEXCHANGE_SITES = tuple(s for s in STACKEXCHANGE_SIZES if not s.startswith("stackoverflow"))

OPENSUBTITLES_URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/{release}/mono/en.txt.gz"
OPENSUBTITLES_SIZES = {"v2018": 3_663_376_519, "v2024": 9_508_584_209}

CORPORA = {
    "wikipedia": ("essay, general", "English Wikipedia (2023-11-01)", "CC BY-SA 4.0"),
    "stackexchange": ("code", "technical Stack Exchange sites (April 2024 dump)",
                      "CC BY-SA 4.0"),
    "opensubtitles": ("chat", "OpenSubtitles (OPUS), English", "see opus.nlpl.eu"),
}
SCALES = ("paper", "reduced")


@dataclass(frozen=True)
class Selection:
    """Which files of a corpus to download, and how to sample them."""
    corpus: str
    scale: str                       # paper | reduced | custom
    shards: tuple[int, ...] = ()     # wikipedia
    sites: tuple[str, ...] = ()      # stackexchange
    release: str = ""                # opensubtitles
    stride: int = 1                  # opensubtitles: keep every Nth line

    def files(self) -> list[tuple[str, str, int]]:
        """(url, file name, size in bytes) of every file to download."""
        if self.corpus == "wikipedia":
            return [(WIKIPEDIA_URL.format(file=wikipedia_file(i)), wikipedia_file(i),
                     WIKIPEDIA_SHARD_SIZES[i]) for i in self.shards]
        if self.corpus == "stackexchange":
            return [(STACKEXCHANGE_URL.format(site=s), f"{s}.7z", STACKEXCHANGE_SIZES[s])
                    for s in self.sites]
        return [(OPENSUBTITLES_URL.format(release=self.release), f"en-{self.release}.txt.gz",
                 OPENSUBTITLES_SIZES[self.release])]

    def download_bytes(self) -> int:
        return sum(size for _, _, size in self.files())

    def describe(self) -> dict:
        d = {"corpus": self.corpus, "scale": self.scale}
        if self.corpus == "wikipedia":
            d["shards"] = list(self.shards)
        elif self.corpus == "stackexchange":
            d["sites"] = list(self.sites)
        else:
            d.update(release=self.release, stride=self.stride)
        return d


def selection(corpus: str, scale: str = "paper", *, shards=None, sites=None, release=None,
              stride=None) -> Selection:
    """The files and sampling of one of the paper's corpora at a scale, with optional
    changes (which make it a `custom` selection)."""
    if corpus not in CORPORA:
        raise KeyError(f"unknown corpus {corpus!r}; choose from {sorted(CORPORA)}")
    if scale not in SCALES:
        raise KeyError(f"unknown scale {scale!r}; choose from {SCALES}")
    full = scale == "paper"
    base = Selection(
        corpus, scale,
        shards=tuple(range(WIKIPEDIA_N_SHARDS)) if full
        else tuple(range(0, WIKIPEDIA_N_SHARDS, 4)),
        sites=tuple(STACKEXCHANGE_SIZES) if full else STACKEXCHANGE_SITES,
        release="v2024" if full else "v2018",
        stride=1 if full else 2)
    changes = {k: v for k, v in (("shards", shards), ("sites", sites), ("release", release),
                                 ("stride", stride)) if v is not None}
    for k, v in changes.items():
        if k == "shards" and any(not 0 <= i < WIKIPEDIA_N_SHARDS for i in v):
            raise ValueError(f"Wikipedia shards are 0 to {WIKIPEDIA_N_SHARDS - 1}")
        if k == "sites" and set(v) - set(STACKEXCHANGE_SIZES):
            raise ValueError(f"unknown Stack Exchange sites: {sorted(set(v) - set(STACKEXCHANGE_SIZES))}; "
                             f"known: {', '.join(STACKEXCHANGE_SIZES)}")
        if k == "release" and v not in OPENSUBTITLES_SIZES:
            raise ValueError(f"OpenSubtitles releases: {sorted(OPENSUBTITLES_SIZES)}")
    sel = replace(base, **changes)
    relevant = {"wikipedia": ("shards",), "stackexchange": ("sites",),
                "opensubtitles": ("release", "stride")}[corpus]
    if any(getattr(sel, k) != getattr(base, k) for k in relevant):
        sel = replace(sel, scale="custom")
    return sel


# What the paper's builds produced, to compare a rebuild against. The paper scale's
# figures come from its count tables (bigram tokens = tokens - lines); the reduced
# scale's from its build record. `approx_tokens` estimates the paper scale's tokens from
# its bigram tokens and the reduced build's ratio of lines to bigrams, for display.
PAPER_BUILDS = {
    ("wikipedia", "paper"): {"n_tokens": 3_103_912_104, "n_bigram_tokens": 2_852_052_039,
                             "n_bigram_types": 182_058_304},
    ("stackexchange", "paper"): {"n_bigram_tokens": 4_329_743_212,
                                 "n_bigram_types": 85_382_248,
                                 "approx_tokens": 4_720_000_000},
    ("opensubtitles", "paper"): {"n_bigram_tokens": 5_213_954_696,
                                 "n_bigram_types": 70_473_463,
                                 "approx_tokens": 6_370_000_000},
    ("wikipedia", "reduced"): {"n_tokens": 966_631_462, "n_lines": 75_881_379,
                               "n_bigram_tokens": 890_750_083, "n_bigram_types": 80_348_180},
    ("stackexchange", "reduced"): {"n_tokens": 498_630_072, "n_lines": 41_475_832,
                                   "n_bigram_tokens": 457_154_240,
                                   "n_bigram_types": 19_636_148},
    ("opensubtitles", "reduced"): {"n_tokens": 1_211_749_393, "n_lines": 220_556_126,
                                   "n_bigram_tokens": 991_193_267,
                                   "n_bigram_types": 25_543_572},
}


# --------------------------------------------------------------------------------------
# Downloads
# --------------------------------------------------------------------------------------

def _fetch(url: str, dest: Path, size: int | None, log=print) -> Path:
    """Download `url` to `dest` unless a file of the expected size is already there.
    An interrupted download resumes where it stopped."""
    if dest.exists() and (size is None or dest.stat().st_size == size):
        log(f"  have {dest.name}")
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    log(f"  downloading {dest.name}" + (f" ({size / 1e9:.2f} GB)" if size else "")
        + (f", resuming at {have / 1e9:.2f} GB" if have else ""))
    headers = {"User-Agent": "ai-intelligibility"}
    if have:
        headers["Range"] = f"bytes={have}-"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req) as resp:
        mode = "ab" if have and resp.status == 206 else "wb"
        with open(part, mode) as fh:
            shutil.copyfileobj(resp, fh, length=1 << 22)
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"{dest.name}: got {part.stat().st_size:,} bytes, expected "
                           f"{size:,}. Run the command again to resume; if it fails again, "
                           f"the source may have changed (delete {part} to start over).")
    part.rename(dest)
    return dest


def download(sel: Selection, dest: Path, log=print) -> list[Path]:
    """Download the files of a selection into `dest`; returns their paths."""
    return [_fetch(url, dest / name, size, log) for url, name, size in sel.files()]


def iter_selection(sel: Selection, files: list[Path]) -> Iterator[tuple[str, str]]:
    if sel.corpus == "wikipedia":
        return iter_wikipedia(files)
    if sel.corpus == "stackexchange":
        return iter_stackexchange(files)
    return iter_opensubtitles(files[0], stride=sel.stride)


# --------------------------------------------------------------------------------------
# Readers: each yields (doc_id, markdown)
# --------------------------------------------------------------------------------------

def normalize_wikipedia(text: str) -> str:
    """Put every line of a Wikipedia article in its own markdown block.

    In this dump a single newline always separates structure (a section heading from its
    body, one list item from the next) and never wraps a paragraph. Read as markdown, a
    single newline is a soft break inside one paragraph, so the heading would run into
    the body and make a bigram nobody wrote ("etymology the"). A blank line between
    lines makes each its own block, and stripping leading spaces stops an indented list
    line from being read as a code block."""
    return "\n\n".join(ln for ln in (line.strip() for line in text.split("\n")) if ln)


def iter_wikipedia(paths: list[Path]) -> Iterator[tuple[str, str]]:
    import pyarrow.parquet as pq

    for path in paths:
        for rb in pq.ParquetFile(path).iter_batches(batch_size=200, columns=["id", "text"]):
            for doc_id, text in zip(rb.column("id").to_pylist(),
                                    rb.column("text").to_pylist()):
                if text:
                    yield f"wiki:{doc_id}", normalize_wikipedia(text)


_ATTR_RE = re.compile(rb'(\w+)="([^"]*)"')


def seven_zip() -> str:
    for exe in ("7z", "7zz", "7za"):
        if shutil.which(exe):
            return exe
    raise RuntimeError("the Stack Exchange dump is in .7z archives: install 7-Zip "
                       "(macOS: brew install sevenzip; Debian/Ubuntu: apt install p7zip-full)")


def iter_stackexchange(archives: list[Path]) -> Iterator[tuple[str, str, str]]:
    """Questions and answers from each site's `Posts.xml`, as `(doc_id, html, "html")`:
    the build's workers convert the HTML back to markdown.

    Post bodies are stored as HTML. Converting them to markdown (`html_to_markdown`)
    lets the tokenizer treat them like the measured text: a `<code>` span becomes inline
    code and is dropped with a boundary, instead of `pandas read_csv` being counted as
    prose. The file is read line by line with a regular expression rather than an XML
    parser: it is one `<row .../>` per line, and it contains control characters that
    make a strict parser stop partway."""
    exe = seven_zip()
    for archive in archives:
        site = archive.name.removesuffix(".7z")
        proc = subprocess.Popen([exe, "x", "-so", str(archive), "Posts.xml"],
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                if b"<row" not in line:
                    continue
                attrs = dict(_ATTR_RE.findall(line))
                body = attrs.get(b"Body")
                # PostTypeId 1 = question, 2 = answer; tag wikis and the like are skipped.
                if not body or attrs.get(b"PostTypeId") not in (b"1", b"2"):
                    continue
                yield (f"{site}:{attrs.get(b'Id', b'?').decode()}",
                       body.decode("utf-8", "replace"), "html")
        finally:
            proc.stdout.close()
            proc.wait()


def iter_opensubtitles(path: Path, stride: int = 1,
                       lines_per_doc: int = 20_000) -> Iterator[tuple[str, str]]:
    """Every `stride`-th subtitle line. The file has one line per subtitle and no
    document structure; consecutive lines are not continuous speech, so each line is
    its own block (a blank line between them) and no n-gram runs from one to the next.
    Lines are grouped into documents only so that work can be shared out."""
    lines: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as fh:
        for i, line in enumerate(fh):
            if i % stride:
                continue
            line = line.strip()
            if line:
                lines.append(line)
            if len(lines) >= lines_per_doc:
                yield f"opensub:{i}", "\n\n".join(lines)
                lines = []
    if lines:
        yield "opensub:tail", "\n\n".join(lines)


def iter_files(paths: list[str | Path], text_col: str = "text") -> Iterator[tuple[str, str]]:
    """Your own corpus. Each `.txt` or `.md` file is one document (markdown is read as
    markdown: code blocks are skipped, headings and list items are boundaries); `.gz`
    and `.zst` text files are read the same way; a table (`.csv`, `.tsv`, `.parquet`,
    `.jsonl`) gives one document per row of `text_col`. Directories are searched for
    such files. For a corpus with one sentence or utterance per line, use
    `iter_lines`, which keeps n-grams from running across lines."""
    from ..io.readers import read_table

    for p in _expand(paths):
        name = p.name.lower()
        if name.endswith((".txt", ".md")):
            yield str(p), p.read_text(encoding="utf-8", errors="replace")
        elif name.endswith((".txt.gz", ".md.gz")):
            with gzip.open(p, "rt", encoding="utf-8", errors="replace") as fh:
                yield str(p), fh.read()
        elif name.endswith((".txt.zst", ".md.zst")):
            yield str(p), _read_zst(p)
        else:
            df = read_table(str(p))
            if text_col not in df.columns:
                raise KeyError(f"{p}: no column {text_col!r} (columns: {list(df.columns)}); "
                               "pass --text-col")
            for i, t in enumerate(df[text_col]):
                if isinstance(t, str) and t.strip():
                    yield f"{p}:{i}", t


def iter_lines(paths: list[str | Path], lines_per_doc: int = 20_000
               ) -> Iterator[tuple[str, str]]:
    """A corpus with one sentence or utterance per line (plain, `.gz` or `.zst`): each
    line is its own block, as for OpenSubtitles."""
    for p in _expand(paths):
        lines: list[str] = []
        for k, line in enumerate(_open_text(p)):
            line = line.strip()
            if line:
                lines.append(line)
            if len(lines) >= lines_per_doc:
                yield f"{p}:{k}", "\n\n".join(lines)
                lines = []
        if lines:
            yield f"{p}:tail", "\n\n".join(lines)


_CORPUS_SUFFIXES = (".txt", ".md", ".gz", ".zst", ".csv", ".tsv", ".parquet", ".jsonl")


def _expand(paths) -> list[Path]:
    out: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            out += sorted(f for f in p.rglob("*") if f.is_file()
                          and f.name.lower().endswith(_CORPUS_SUFFIXES))
        elif p.exists():
            out.append(p)
        else:
            raise FileNotFoundError(p)
    if not out:
        raise FileNotFoundError(f"no corpus files in {[str(p) for p in paths]}")
    return out


def _open_text(p: Path):
    if p.name.endswith(".gz"):
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    if p.name.endswith(".zst"):
        proc = subprocess.Popen(["zstd", "-dcq", str(p)], stdout=subprocess.PIPE,
                                text=True, encoding="utf-8", errors="replace")
        return proc.stdout
    return open(p, encoding="utf-8", errors="replace")


def _read_zst(p: Path) -> str:
    return subprocess.run(["zstd", "-dcq", str(p)], check=True, capture_output=True
                          ).stdout.decode("utf-8", "replace")


# --------------------------------------------------------------------------------------
# HTML -> markdown (Stack Exchange post bodies)
# --------------------------------------------------------------------------------------

_BLOCK_TAGS = frozenset({
    "p", "div", "blockquote", "h1", "h2", "h3", "h4", "h5", "h6",
    "ul", "ol", "table", "thead", "tbody", "tr", "td", "th", "br", "hr",
})


class _HTMLToMarkdown(HTMLParser):
    """HTML post body -> approximately the markdown it was rendered from. Only what the
    tokenizer acts on needs to survive: code versus prose, block boundaries, list items,
    link text. Emphasis is dropped, as the markdown reader would drop it."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self._pre = 0
        self._skip = 0
        self._href = ""

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "pre":
            self._pre += 1
            self.out.append("\n\n```\n")
        elif tag == "code":
            if not self._pre:
                self.out.append("`")
        elif tag == "li":
            self.out.append("\n\n- ")
        elif tag == "a":
            self._href = dict(attrs).get("href") or ""
            self.out.append("[")
        elif tag == "img" or tag in _BLOCK_TAGS:
            self.out.append("\n\n")

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag == "pre":
            self._pre = max(0, self._pre - 1)
            self.out.append("\n```\n\n")
        elif tag == "code":
            if not self._pre:
                self.out.append("`")
        elif tag == "a":
            self.out.append(f"]({self._href})")
        elif tag in _BLOCK_TAGS:
            self.out.append("\n\n")

    def handle_data(self, data):
        if self._skip:
            return
        # Outside <pre>, a newline in HTML is just a space.
        self.out.append(data if self._pre else re.sub(r"\s+", " ", data))


_BLANKS_RE = re.compile(r"\n{3,}")


def html_to_markdown(body: str) -> str:
    """A post body as stored in `Posts.xml` (HTML, attribute-escaped) -> markdown."""
    p = _HTMLToMarkdown()
    p.feed(_html.unescape(body))
    p.close()
    return _BLANKS_RE.sub("\n\n", "".join(p.out)).strip()


def describe() -> str:
    """A table of the paper's corpora at both scales, for `build-reference --list`."""
    rows = ["corpus          register        scale     download  tokens (paper's build)"]
    for name, (register, _desc, _lic) in CORPORA.items():
        for scale in SCALES:
            sel = selection(name, scale)
            known = PAPER_BUILDS[(name, scale)]
            tokens = known.get("n_tokens") or known["approx_tokens"]
            approx = "" if "n_tokens" in known else "about "
            rows.append(f"{name:<15} {register:<15} {scale:<8} {sel.download_bytes() / 1e9:>6.1f} GB"
                        f"   {approx}{tokens / 1e9:.2f} billion")
    return "\n".join(rows)
