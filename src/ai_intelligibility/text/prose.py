"""Markdown -> boundary-preserving prose segments.

Two rules drive everything here:

1. **Parse to an AST, never regex-strip the markdown.** `markdown-it-py` gives us the
   code/table/link node types and, more importantly, the *block boundaries* the n-gram counts need.
   Regexes are used only *inside* plain-text leaves, where there is no markup left to
   mis-parse.
2. **A dropped span leaves a boundary, never a hole.** Deleting `` `ess_threshold` ``
   from "the `ess_threshold` parameter" without a boundary manufactures the bigram
   *the parameter*. With 8k inline-code spans in the reference corpus that would inject
   thousands of artifacts straight into the low-frequency tail the n-gram measures
   read.

The output is a list of `Segment`s. A segment is a run of prose that no n-gram may span
*out of*: consecutive segments are separated by a hard boundary (block end, list item,
table cell, heading, or the site of a dropped span). Sentence boundaries *inside* a
segment are found later, in `text.tokenize`.

Every segment carries a span map back into the original markdown, so each token can be
shown in its raw context during a qualitative audit.
"""
from __future__ import annotations

import re
from bisect import bisect_right
from collections import Counter
from dataclasses import dataclass, field

from markdown_it import MarkdownIt

__all__ = [
    "Segment",
    "ProseDoc",
    "parse_markdown",
    "PATH_SEGMENTS",
    "DROP_KINDS",
]

# --------------------------------------------------------------------------------------
# Drop patterns, applied to plain-text leaves only (the AST has already removed markup).
# --------------------------------------------------------------------------------------

# Directory names common enough that `X/Y` is a path rather than a slash compound.
# Deliberately conservative: the measured false positives (`venv/lib`, `docs/plan`,
# `packages/genlm`, `users/<name>`, `src/main`, `claude/projects`) are all covered,
# while generic words that make real slash compounds (`train/test`, `main/master`,
# `data/model`) are left out so `and/or`-style pairs survive to the tokenizer's slash
# rule.
PATH_SEGMENTS = (
    r"src|lib|bin|usr|var|etc|opt|tmp|home|users|node_modules|dist|build|venv|"
    r"site-packages|packages|vendor|scripts|configs|docs|projects|__pycache__|\.git"
)

_FILE_EXT = (
    r"py|pyx|pxd|pyi|js|jsx|ts|tsx|json|jsonl|ya?ml|md|txt|rst|c|h|cc|cpp|hpp|rs|go|rb|"
    r"sh|zsh|bash|toml|cfg|ini|csv|tsv|html|css|scss|xml|lock|parquet|zst|gz|tar|sql|"
    r"ipynb|pkl|npz|log|env|so|dylib|dll|exe|pdf|png|jpe?g|svg|gif"
)

# (name, kind, pattern). Names are unique because Python requires it of group names;
# `kind` is what the markup `census` counts. Order is significant — URLs before paths
# (a URL contains slashes), math before paths (`$a/b$`), paths before the slash rule.
_DROP_SPECS: list[tuple[str, str, str]] = [
    ("url_scheme", "url", r"(?:https?|ftp|file)://[^\s<>()\[\]{}]+"),
    ("url_www", "url", r"\bwww\.[^\s<>()\[\]{}]+"),
    # `$$…$$` is always display math. `$…$` needs two guards or it eats prose: the
    # measured failure is "a Yamaha FG800 (~$200) … don't buy a $60 junker", where a
    # naive closed-`$` pattern swallows the whole sentence between two prices. So the
    # character after the opening `$` may not be a digit or space (excludes every
    # amount), and _is_inline_math() then requires the content to look like TeX.
    ("math_display", "math", r"\$\$[^\n]+?\$\$"),
    ("math_paren", "math", r"\\\([^\n]+?\\\)"),
    ("math_bracket", "math", r"\\\[[^\n]+?\\\]"),
    ("math_inline", "math", r"\$(?![\s\d])[^$\n]{1,120}?\$"),
    # Leading `/`, `./`, `../`, `~/` — the lookbehind keeps `and/or` out of this branch.
    ("path_rooted", "path", r"(?<![\w)])(?:\.{1,2}|~)?/[\w.~@+-]+(?:/[\w.~@+-]+)*/?"),
    ("path_deep", "path", r"\b[\w.~@+-]+(?:/[\w.~@+-]+){2,}/?"),
    ("path_file", "path", r"\b[\w~@+-]+/[\w~@+-]*\.[A-Za-z]\w{0,5}\b"),
    ("path_seg_l", "path", rf"\b(?:{PATH_SEGMENTS})/[\w.~@+-]+"),
    ("path_seg_r", "path", rf"\b[\w.~@+-]+/(?:{PATH_SEGMENTS})\b"),
    ("path_ext", "path", rf"\b[\w~@+-]+\.(?:{_FILE_EXT})\b"),
    # Bare extensions used as nouns — "the .c files", "the .so files". Without this they
    # tokenize to `c` / `so` and manufacture the bigrams *the c*, *c files*.
    ("path_bare_ext", "path", rf"(?<![\w.])\.(?:{_FILE_EXT})\b"),
    ("url_domain", "url", r"\b[a-zA-Z0-9][\w-]*(?:\.[\w-]+)*"
                          r"\.(?:com|org|net|io|edu|gov|dev|ai|co|uk|de|fr|jp|xyz)"
                          r"\b(?:/[^\s]*)?"),
    # Residual identifiers: snake_case and call syntax that survived code stripping.
    ("ident_snake", "identifier", r"\b\w*_\w+\b"),
    # Dotted attribute access that escaped a code span: `inquirer.prompt`, `os.system`.
    # The `\w+` after the dot needs two characters, which keeps `e.g` / `i.e` / `U.S`
    # (and every decimal, which cannot start with [a-z_]) out of this branch.
    ("ident_dotted", "identifier", r"\b[a-z_]\w*(?:\.[a-z_]\w+)+\b"),
    ("ident_call", "identifier", r"\b\w+\(\s*\)"),
    ("arrow_ascii", "arrow", r"<-{1,2}|-{1,2}>|<=>|<->|=>"),
    ("arrow_uni", "arrow", "[←-⇿⟰-⟿⬀-⯿]+"),
    ("greek", "symbol", "[Ͱ-Ͽἀ-῿]+"),
    ("mathop", "symbol", "[∀-⋿⨀-⫿±×÷√∅]+"),
    ("emoji", "symbol", "[\U0001f000-\U0001faff☀-➿️⭐]+"),
]

DROP_KINDS = tuple(dict.fromkeys(kind for _, kind, _ in _DROP_SPECS))

# An inline drop of one of these kinds does not end the segment.
# It is replaced by the word `PLACEHOLDER`, so the sentence around it stays whole for the
# parser ("`foo()` fails because ..." -> "X fails because ..."); the tokenizer skips the
# word, so n-gram windows still never span the dropped span. Arrows and symbols keep
# their boundary.
PLACEHOLDER = "X"
PLACEHOLDER_KINDS = frozenset({"url", "math", "path", "identifier"})

_TEX_CHARS = frozenset("\\^_={}")


def _is_inline_math(span: str) -> bool:
    """Second gate on `$…$`: TeX markup, or short enough to be a bare variable."""
    body = span[1:-1]
    return bool(_TEX_CHARS & set(body)) or len(body) <= 6


# A drop candidate that fails its validator is left in place as ordinary prose.
_DROP_VALIDATORS = {"math_inline": _is_inline_math}

_DROP_RE = re.compile(
    "|".join(f"(?P<{name}>{pat})" for name, _, pat in _DROP_SPECS)
)
_DROP_KIND_BY_NAME = {name: kind for name, kind, _ in _DROP_SPECS}

_DASHES = re.compile("[–—]")


# --------------------------------------------------------------------------------------
# Segments
# --------------------------------------------------------------------------------------

@dataclass(slots=True)
class Segment:
    """Prose between two hard boundaries, plus a map back to the source markdown.

    `spans` is a list of (segment_start, segment_end, source_start) triples. It is a run
    map rather than a per-character array because it has to survive gigatoken reference
    corpora, and because it is usually a single entry: only a soft line break inside a
    word (a line-break hyphen) makes a segment's source discontiguous.
    """

    kind: str
    text: str = ""
    spans: list[tuple[int, int, int]] = field(default_factory=list)
    # Segment offsets where an inline code span (or path, URL, identifier, maths) was
    # replaced by `PLACEHOLDER`: the parser sees a word there, the tokenizer
    # skips it and starts a new n-gram run after it.
    placeholders: list[int] = field(default_factory=list)

    def append(self, text: str, src_start: int) -> None:
        if not text:
            return
        start = len(self.text)
        # Extend the previous run when the source is contiguous with it.
        if self.spans:
            p_start, p_end, p_src = self.spans[-1]
            if p_src + (p_end - p_start) == src_start:
                self.spans[-1] = (p_start, p_end + len(text), p_src)
                self.text += text
                return
        self.spans.append((start, start + len(text), src_start))
        self.text += text

    def src_index(self, i: int) -> int:
        """Source offset of segment character `i` (clamped into the nearest run)."""
        if not self.spans:
            return 0
        starts = [s for s, _, _ in self.spans]
        k = bisect_right(starts, i) - 1
        if k < 0:
            k = 0
        seg_start, seg_end, src_start = self.spans[k]
        return src_start + min(max(i - seg_start, 0), max(seg_end - seg_start - 1, 0))

    def src_span(self, start: int, end: int) -> tuple[int, int]:
        """Source (start, end) for the half-open segment slice [start, end)."""
        if end <= start:
            s = self.src_index(start)
            return s, s
        return self.src_index(start), self.src_index(end - 1) + 1


@dataclass(slots=True)
class ProseDoc:
    segments: list[Segment]
    census: Counter
    n_unaligned: int = 0


# --------------------------------------------------------------------------------------
# Walker
# --------------------------------------------------------------------------------------

# `table` and `strikethrough` are not in the CommonMark preset but both occur in the
# corpus (716 table rows over 110 replies); linkify is deliberately left off — bare URLs
# are caught by the url_domain drop rule, which avoids a dependency on linkify-it-py.
def _make_parser() -> MarkdownIt:
    return MarkdownIt("commonmark").enable(["table", "strikethrough"])


_PARSER = _make_parser()

# markdown-it block tokens that open a segment, and the census key each one increments.
_SEGMENT_OPEN = {
    "paragraph_open": ("paragraph", None),
    "heading_open": ("heading", "heading"),
    "th_open": ("table_cell", "table_cell"),
    "td_open": ("table_cell", "table_cell"),
}
_BOUNDARY_ONLY = {
    "list_item_open": "list_item",
    "list_item_close": None,
    "blockquote_open": "blockquote",
    "blockquote_close": None,
    "tr_open": "table_row",
    "hr": "thematic_break",
}
_BLOCK_DROP = {
    "fence": "code_fence",
    "code_block": "code_fence",
    "html_block": "html",
}


# Text that would run on from a placeholder into one tokenizer chunk ("X-based", "Xs").
_FUSES = re.compile(r"[^\W_]|[-‐‑‒–—/.,'’][^\W_]")


class _Walker:
    _ph_open = False   # the last thing added was a placeholder

    def __init__(self, text: str) -> None:
        self.text = text
        self.cursor = 0
        self.census: Counter = Counter()
        self.segments: list[Segment] = []
        self.current: Segment | None = None
        self.n_unaligned = 0
        self.list_depth = 0
        self.quote_depth = 0
        self.line_starts = [0]
        for i, ch in enumerate(text):
            if ch == "\n":
                self.line_starts.append(i + 1)
        self.line_starts.append(len(text))

    # -- segment plumbing ---------------------------------------------------------
    def _open(self, kind: str) -> None:
        self._close()
        self.current = Segment(kind)

    def _close(self) -> None:
        if self.current is not None and self.current.text.strip():
            self.segments.append(self.current)
        self.current = None

    def _boundary(self) -> None:
        """End the current segment; a fresh one of the same kind continues after it."""
        if self.current is None:
            return
        kind = self.current.kind
        self._close()
        self.current = Segment(kind)

    def _add(self, text: str, src_start: int) -> None:
        if self.current is None:
            self.current = Segment("paragraph")
        if self._ph_open and _FUSES.match(text):
            # "`foo`-based" must not become the one chunk "X-based", which the tokenizer
            # would skip whole.
            self.current.append(" ", src_start)
        self._ph_open = False
        self.current.append(text, src_start)

    def _placeholder(self, src_start: int) -> None:
        """Put `PLACEHOLDER` where a span was dropped, space-separated from the text
        before it, and record where it sits."""
        if self.current is None:
            self.current = Segment("paragraph")
        cur = self.current
        if cur.text and not cur.text[-1].isspace():
            cur.append(" ", src_start)
        cur.placeholders.append(len(cur.text))
        cur.append(PLACEHOLDER, src_start)
        self._ph_open = True
        self.census["placeholder"] += 1

    # -- source alignment ---------------------------------------------------------
    def _locate(self, needle: str) -> tuple[int, bool]:
        """Forward-find `needle` from the cursor; returns (source start, exact)."""
        if not needle:
            return self.cursor, True
        pos = self.text.find(needle, self.cursor)
        if pos >= 0:
            self.cursor = pos + len(needle)
            return pos, True
        # Entity/escape decoding (`\*` -> `*`, `&amp;` -> `&`) makes token.content differ
        # from the source. Fall back to the longest prefix that still locates, so the
        # offsets stay near-right instead of drifting for the rest of the reply.
        for k in (48, 24, 12, 6):
            if len(needle) > k:
                pos = self.text.find(needle[:k], self.cursor)
                if pos >= 0:
                    self.cursor = pos + k
                    self.n_unaligned += 1
                    return pos, False
        self.n_unaligned += 1
        return self.cursor, False

    def _skip_line(self, tok) -> None:
        if tok.map:
            end = self.line_starts[min(tok.map[1], len(self.line_starts) - 1)]
            self.cursor = max(self.cursor, end)

    def _resync(self, tok) -> None:
        if tok.map:
            start = self.line_starts[min(tok.map[0], len(self.line_starts) - 1)]
            self.cursor = max(self.cursor, start)

    # -- text leaves --------------------------------------------------------------
    def _emit_text(self, content: str, src_start: int) -> None:
        pos = 0
        for m in _DROP_RE.finditer(content):
            validator = _DROP_VALIDATORS.get(m.lastgroup)
            if validator is not None and not validator(m.group()):
                continue
            if m.start() > pos:
                self._add(content[pos:m.start()], src_start + pos)
            kind = _DROP_KIND_BY_NAME[m.lastgroup]
            self.census[kind] += 1
            if kind in PLACEHOLDER_KINDS:
                self._placeholder(src_start + m.start())
            else:
                self._boundary()
            pos = m.end()
        if pos < len(content):
            self._add(content[pos:], src_start + pos)

    # -- inline walk ---------------------------------------------------------------
    def _inline(self, tok) -> None:
        for child in tok.children or ():
            t = child.type
            if t == "text":
                src, _exact = self._locate(child.content)
                self._emit_text(child.content, src)
            elif t == "code_inline":
                self.census["code_inline"] += 1
                src, _exact = self._locate(child.content)
                self._placeholder(src)
            elif t == "softbreak":
                # A soft line break is not a hard boundary — but a hyphen sitting on
                # it is a line-break hyphen, and the two fragments must rejoin as one word
                # rather than become a spurious hyphen bigram.
                cur = self.current
                if cur is not None and cur.text.endswith("-"):
                    self.census["hyphen_line_break"] += 1
                    cur.text = cur.text[:-1]
                    s, e, src = cur.spans[-1]
                    if e - s <= 1:
                        cur.spans.pop()
                    else:
                        cur.spans[-1] = (s, e - 1, src)
                else:
                    self._add(" ", self.cursor)
            elif t == "hardbreak":
                self._boundary()
            elif t in ("strong_open", "strong_close"):
                if t == "strong_open":
                    self.census["bold"] += 1
            elif t in ("em_open", "em_close"):
                if t == "em_open":
                    self.census["italic"] += 1
            elif t in ("s_open", "s_close"):
                pass
            elif t == "link_open":
                # Unwrapped, deliberately without a boundary: an href occupies no
                # reading position, so the anchor text flows into the surrounding
                # prose exactly as a reader takes it. A *bare* URL is different — it
                # is a word slot, and the url drop rule bounds it.
                self.census["link"] += 1
            elif t == "link_close":
                pass
            elif t == "image":
                self.census["image"] += 1
                self._boundary()
            elif t == "html_inline":
                self.census["html"] += 1
                self._locate(child.content)
                self._boundary()

    # -- entry point ---------------------------------------------------------------
    def run(self, tokens) -> ProseDoc:
        for tok in tokens:
            t = tok.type
            if t in _BLOCK_DROP:
                self.census[_BLOCK_DROP[t]] += 1
                self._close()
                self._skip_line(tok)
            elif t in _SEGMENT_OPEN:
                kind, census_key = _SEGMENT_OPEN[t]
                self._resync(tok)
                if census_key:
                    self.census[census_key] += 1
                # A paragraph is only ever *nested* inside a list item or blockquote;
                # naming the segment for the enclosing block keeps the markup census and
                # the per-kind breakdown meaningful.
                if kind == "paragraph":
                    if self.list_depth:
                        kind = "list_item"
                    elif self.quote_depth:
                        kind = "blockquote"
                self._open(kind)
            elif t in ("paragraph_close", "heading_close", "th_close", "td_close"):
                self._close()
            elif t in _BOUNDARY_ONLY:
                key = _BOUNDARY_ONLY[t]
                if key:
                    self.census[key] += 1
                if t == "list_item_open":
                    self.list_depth += 1
                elif t == "list_item_close":
                    self.list_depth = max(0, self.list_depth - 1)
                elif t == "blockquote_open":
                    self.quote_depth += 1
                elif t == "blockquote_close":
                    self.quote_depth = max(0, self.quote_depth - 1)
                self._close()
            elif t == "bullet_list_open":
                self.census["bullet_list"] += 1
                self._close()
            elif t == "ordered_list_open":
                self.census["ordered_list"] += 1
                self._close()
            elif t == "table_open":
                self.census["table"] += 1
                self._close()
            elif t == "inline":
                self._inline(tok)
        self._close()

        for seg in self.segments:
            self.census["em_dash"] += seg.text.count("—")
            self.census["en_dash"] += seg.text.count("–")
        return ProseDoc(self.segments, self.census, self.n_unaligned)


def parse_markdown(md_text: str) -> ProseDoc:
    """Markdown -> prose segments separated by hard n-gram boundaries."""
    if not md_text:
        return ProseDoc([], Counter(), 0)
    walker = _Walker(md_text)
    return walker.run(_PARSER.parse(md_text))
